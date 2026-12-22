from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple, Union

from .bench import BenchmarkResult, GatePolicy, benchmark as benchmark_service, measure_baseline, summarize_results
from .chat_prompt import fallback_chat_prompt, render_chat, render_chat_prompt  # noqa: F401
from .core import (
    DEFAULT_MAX_DRAFT_TOKENS,
    DEFAULT_MAX_SUFFIX_TOKENS,
    DEFAULT_NGRAM,
    RunStats,
    Token,
    machboost,
)
from .generation import output_token_limit
from .reasoning import ThinkingStreamSplitter

TEXT_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".css",
    ".go",
    ".h",
    ".html",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".py",
    ".rs",
    ".swift",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".yaml",
    ".yml",
}

SKIP_DIRS = {".git", ".cache", "build", "dist", "node_modules", "target", "vendor"}


@dataclass(frozen=True)
class AcceleratorResult:
    text: str
    tokens: Tuple[Token, ...]
    stats: RunStats


@dataclass(frozen=True)
class DraftSettings:
    """Per-request settings that do not affect the loaded weights."""

    ngram: int = DEFAULT_NGRAM
    max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS
    candidate_limit: int = 1
    reentry_probe_tokens: int = 0
    boost_enabled: bool = True
    cache_enabled: Optional[bool] = None


class LiteralContext(tuple):
    """Context text that must never be interpreted as file paths."""


@dataclass(frozen=True)
class CalibrationResult:
    enabled: bool
    summary: dict[str, Any]
    results: Tuple[BenchmarkResult, ...]


class Accelerator:
    def __init__(
        self,
        service,
        *,
        context_texts: Optional[Iterable[str]] = None,
        ngram: int = DEFAULT_NGRAM,
        max_suffix_tokens: int = DEFAULT_MAX_SUFFIX_TOKENS,
        max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS,
        candidate_limit: int = 1,
        reentry_probe_tokens: int = 0,
        boost_enabled: bool = True,
    ) -> None:
        self.service = service
        self.context_texts = tuple(context_texts or ())
        self.ngram = ngram
        self.max_suffix_tokens = max_suffix_tokens
        self.max_draft_tokens = max_draft_tokens
        self.candidate_limit = max(1, int(candidate_limit))
        self.reentry_probe_tokens = max(0, int(reentry_probe_tokens))
        self.boost_enabled = bool(boost_enabled)
        self.cache_enabled: Optional[bool] = None
        self.on_stop: Optional[Callable[[], None]] = None
        self.context_tokens = self._encode_many(self.context_texts)

    @classmethod
    def from_mlx(
        cls,
        model: str,
        *,
        context: Optional[Union[Iterable[str], str]] = None,
        context_paths: Optional[Union[Iterable[str], str]] = None,
        max_context_chars: int = 200_000,
        ngram: int = DEFAULT_NGRAM,
        max_suffix_tokens: int = DEFAULT_MAX_SUFFIX_TOKENS,
        max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS,
        candidate_limit: int = 1,
        reentry_probe_tokens: int = 0,
        tokenizer_config: Optional[dict] = None,
        model_config: Optional[dict] = None,
        adapter_path: Optional[str] = None,
        lazy: bool = False,
        revision: Optional[str] = None,
        min_verify_margin: float = 0.0,
        cache_enabled: bool = True,
        boost_enabled: bool = True,
    ) -> "Accelerator":
        from machboost.adapters import MLXCausalLMService

        service = MLXCausalLMService.from_pretrained(
            model,
            tokenizer_config=tokenizer_config,
            model_config=model_config,
            adapter_path=adapter_path,
            lazy=lazy,
            revision=revision,
            min_verify_margin=min_verify_margin,
            cache_enabled=cache_enabled,
        )
        context_texts = resolve_context(context, max_chars=max_context_chars)
        context_texts += read_context_paths(context_paths, max_chars=max_context_chars - sum(map(len, context_texts)))
        return cls(
            service,
            context_texts=context_texts,
            ngram=ngram,
            max_suffix_tokens=max_suffix_tokens,
            max_draft_tokens=max_draft_tokens,
            candidate_limit=candidate_limit,
            reentry_probe_tokens=reentry_probe_tokens,
            boost_enabled=boost_enabled,
        )

    @classmethod
    def from_huggingface(
        cls,
        model: str,
        *,
        context: Optional[Union[Iterable[str], str]] = None,
        context_paths: Optional[Union[Iterable[str], str]] = None,
        max_context_chars: int = 200_000,
        ngram: int = DEFAULT_NGRAM,
        max_suffix_tokens: int = DEFAULT_MAX_SUFFIX_TOKENS,
        max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS,
        candidate_limit: int = 1,
        reentry_probe_tokens: int = 0,
        device: Optional[str] = None,
        local_files_only: bool = False,
        torch_dtype=None,
        model_kwargs: Optional[dict] = None,
        tokenizer_kwargs: Optional[dict] = None,
        min_verify_margin: float = 0.0,
        boost_enabled: bool = True,
    ) -> "Accelerator":
        from machboost.adapters import HuggingFaceCausalLMService

        service = HuggingFaceCausalLMService.from_pretrained(
            model,
            device=device,
            local_files_only=local_files_only,
            torch_dtype=torch_dtype,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
            min_verify_margin=min_verify_margin,
        )
        context_texts = resolve_context(context, max_chars=max_context_chars)
        context_texts += read_context_paths(context_paths, max_chars=max_context_chars - sum(map(len, context_texts)))
        return cls(
            service,
            context_texts=context_texts,
            ngram=ngram,
            max_suffix_tokens=max_suffix_tokens,
            max_draft_tokens=max_draft_tokens,
            candidate_limit=candidate_limit,
            reentry_probe_tokens=reentry_probe_tokens,
            boost_enabled=boost_enabled,
        )

    def with_settings(self, settings: DraftSettings) -> "Accelerator":
        """Share the loaded model while drafting with one request's settings."""
        view = copy(self)
        for name, value in asdict(settings).items():
            setattr(view, name, value)
        return view

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        context: Optional[Union[Iterable[str], str]] = None,
        stop_tokens: Optional[Iterable[Token]] = None,
        stop_strings: Optional[Iterable[str]] = None,
        on_text: Optional[Callable[[str], None]] = None,
        generation_options: Optional[dict[str, Any]] = None,
    ):
        result = self.generate_result(
            prompt,
            max_tokens=max_tokens,
            context=context,
            stop_tokens=stop_tokens,
            stop_strings=stop_strings,
            on_text=on_text,
            generation_options=generation_options,
        )
        return result.text, result.stats

    def generate_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int = 128,
        context: Optional[Union[Iterable[str], str]] = None,
        on_text: Optional[Callable[[str], None]] = None,
        on_thinking: Optional[Callable[[str], None]] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        enable_thinking: bool | str = False,
        stop_strings: Optional[Iterable[str]] = None,
        generation_options: Optional[dict[str, Any]] = None,
    ):
        prompt, templated = render_chat(
            self.service,
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
        )
        stop_tokens = service_stop_token_ids(self.service)
        # A generic prompt has no end token of its own, so the model may start
        # writing the next speaker. A real template makes those labels content.
        default_stops = CHAT_STOP_STRINGS if templated else GENERIC_STOP_STRINGS
        chat_stop_strings = tuple(dict.fromkeys((*default_stops, *(stop_strings or ()))))
        splitter = ThinkingStreamSplitter()
        reasoning_parts: list[str] = []
        content_parts: list[str] = []

        def emit_split(text: str, *, final: bool = False) -> None:
            delta = splitter.feed(text, final=final)
            if delta.reasoning:
                reasoning_parts.append(delta.reasoning)
                if on_thinking is not None:
                    on_thinking(delta.reasoning)
            if delta.content:
                content_parts.append(delta.content)
                if on_text is not None:
                    on_text(delta.content)

        streamer = ChatTextStreamer(emit_split, chat_stop_strings)

        def push(text: str) -> None:
            streamer.push(text)
            if streamer.stopped and self.on_stop is not None:
                self.on_stop()

        result = self.generate_result(
            prompt,
            max_tokens=max_tokens,
            context=context,
            stop_tokens=stop_tokens,
            stop_strings=chat_stop_strings,
            on_text=push,
            generation_options=generation_options,
        )
        streamer.finish()
        emit_split("", final=True)
        text = clean_chat_response("".join(content_parts))
        thinking = "".join(reasoning_parts).strip()
        return text, replace(result.stats, thinking=thinking)

    def generate_result(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        context: Optional[Union[Iterable[str], str]] = None,
        stop_tokens: Optional[Iterable[Token]] = None,
        stop_strings: Optional[Iterable[str]] = None,
        on_text: Optional[Callable[[str], None]] = None,
        generation_options: Optional[dict[str, Any]] = None,
    ) -> AcceleratorResult:
        if self.cache_enabled is not None and hasattr(self.service, "cache_enabled"):
            self.service.cache_enabled = self.cache_enabled
        prompt_tokens = self.service.encode(prompt)
        max_tokens = output_token_limit(
            max_tokens, model=getattr(self.service, "model", None),
            tokenizer=getattr(self.service, "tokenizer", None), prompt_tokens=len(prompt_tokens),
        )
        result = self._decode_prompt(
            prompt_tokens,
            max_tokens=max_tokens,
            context=context,
            stop_tokens=stop_tokens,
            stop_strings=stop_strings,
            on_text=on_text,
            generation_options=generation_options,
        )
        done_reason = "length" if len(result.tokens) >= max_tokens else "stop"
        return replace(result, stats=replace(result.stats, done_reason=done_reason))

    def _decode_prompt(
        self,
        prompt_tokens: Tuple[Token, ...],
        *,
        max_tokens: int,
        context: Optional[Union[Iterable[str], str]],
        stop_tokens: Optional[Iterable[Token]],
        stop_strings: Optional[Iterable[str]],
        on_text: Optional[Callable[[str], None]],
        generation_options: Optional[dict[str, Any]],
    ) -> AcceleratorResult:
        token_streamer = self._on_tokens(on_text)
        run_context_tokens = self.context_tokens + self._encode_many(resolve_context(context))
        if generation_options or not self.boost_enabled or (not run_context_tokens and callable(getattr(self.service, "generate_tokens", None))):
            return self._generate_serial_result(
                prompt_tokens,
                max_tokens=max_tokens,
                stop_tokens=stop_tokens,
                stop_strings=stop_strings,
                on_tokens=token_streamer,
                generation_options=generation_options,
            )

        corpus_tokens = run_context_tokens
        boosted = machboost(
            self.service,
            corpus_tokens=corpus_tokens,
            ngram=self.ngram,
            max_suffix_tokens=self.max_suffix_tokens,
            max_draft_tokens=self.max_draft_tokens,
            candidate_limit=self.candidate_limit,
            reentry_probe_tokens=self.reentry_probe_tokens,
        )
        boosted.drafter.reset(prompt_tokens)
        has_initial_candidate = bool(
            boosted.drafter.candidates(max_tokens=max_tokens, limit=self.candidate_limit)
        )
        if not has_initial_candidate and (
            self.reentry_probe_tokens <= 0
            or not callable(getattr(self.service, "continue_tokens", None))
        ):
            return self._generate_serial_result(
                prompt_tokens,
                max_tokens=max_tokens,
                stop_tokens=stop_tokens,
                stop_strings=stop_strings,
                on_tokens=token_streamer,
                generation_options=generation_options,
            )

        reset_cache = getattr(self.service, "reset_cache", None)
        if callable(reset_cache):
            reset_cache()
        tokens, stats = boosted.generate(
            prompt_tokens,
            max_tokens=max_tokens,
            stop_tokens=stop_tokens,
            on_tokens=token_streamer,
        )
        if token_streamer is not None:
            token_streamer.finish()
        text = truncate_at_stop_strings(self.service.decode(tokens), stop_strings)
        return AcceleratorResult(text=text, tokens=tokens, stats=stats)

    def benchmark(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        context: Optional[Union[Iterable[str], str]] = None,
        gate_policy: Optional[GatePolicy] = None,
    ) -> BenchmarkResult:
        run_context_tokens = self.context_tokens + self._encode_many(resolve_context(context))
        return benchmark_service(
            self.service,
            prompt,
            context_tokens=run_context_tokens,
            max_tokens=max_tokens,
            ngram=self.ngram,
            max_suffix_tokens=self.max_suffix_tokens,
            max_draft_tokens=self.max_draft_tokens,
            candidate_limit=self.candidate_limit,
            gate_policy=gate_policy,
        )

    def calibrate(
        self,
        prompts: Union[Iterable[str], str],
        *,
        max_tokens: int = 24,
        context: Optional[Union[Iterable[str], str]] = None,
        gate_policy: Optional[GatePolicy] = None,
    ) -> CalibrationResult:
        policy = gate_policy or GatePolicy()
        results = tuple(
            self.benchmark(prompt, max_tokens=max_tokens, context=context, gate_policy=policy)
            for prompt in _items(prompts)
        )
        summary = summarize_results(results)
        enabled = (
            summary["rows"] > 0
            and summary["output_match_rate"] == 1.0
            and summary["median_speedup"] >= policy.min_speedup
            and summary["median_acceptance_rate"] >= policy.min_acceptance_rate
        )
        self.boost_enabled = enabled
        return CalibrationResult(enabled=enabled, summary=summary, results=results)

    def _encode_many(self, texts: Iterable[str]) -> Tuple[Token, ...]:
        tokens = []
        for text in texts:
            tokens.extend(self.service.encode(text))
        return tuple(tokens)

    def _on_tokens(self, on_text: Optional[Callable[[str], None]]):
        if on_text is None:
            return None
        return TokenTextStreamer(self.service, on_text)

    def _generate_serial_result(
        self,
        prompt_tokens: Tuple[Token, ...],
        *,
        max_tokens: int,
        stop_tokens: Optional[Iterable[Token]],
        stop_strings: Optional[Iterable[str]],
        on_tokens,
        generation_options: Optional[dict[str, Any]] = None,
    ) -> AcceleratorResult:
        reset_cache = getattr(self.service, "reset_cache", None)
        if callable(reset_cache):
            reset_cache()
        if hasattr(self.service, "forward_calls"):
            self.service.forward_calls = 0

        generate_tokens = getattr(self.service, "generate_tokens", None)
        native_text_streaming = False
        if callable(generate_tokens):
            native_text_streaming = bool(
                on_tokens is not None
                and getattr(self.service, "supports_native_text_streaming", False)
            )
            generate_kwargs = {
                "max_tokens": max_tokens,
                "stop_tokens": stop_tokens,
                "on_tokens": None if native_text_streaming else on_tokens,
            }
            if native_text_streaming:
                generate_kwargs["on_text"] = on_tokens.emit
            if generation_options:
                generate_kwargs["generation_options"] = generation_options
            tokens = tuple(
                generate_tokens(
                    prompt_tokens,
                    **generate_kwargs,
                )
            )
            target_calls = int(getattr(self.service, "forward_calls", len(tokens)))
        else:
            measurement = measure_baseline(
                self.service,
                prompt_tokens,
                max_tokens=max_tokens,
                stop_tokens=stop_tokens,
                on_tokens=on_tokens,
            )
            tokens = measurement.tokens
            target_calls = measurement.target_calls

        native_metrics = getattr(self.service, "last_native_metrics", {})
        if callable(native_metrics):
            native_metrics = native_metrics()
        if not isinstance(native_metrics, dict):
            native_metrics = {}

        if (
            on_tokens is not None
            and not native_text_streaming
            and callable(getattr(on_tokens, "finish", None))
        ):
            on_tokens.finish()

        stats = RunStats(
            generated_tokens=len(tokens),
            baseline_target_calls=target_calls,
            target_calls=target_calls,
            verify_calls=0,
            next_token_calls=target_calls,
            candidate_rounds=0,
            accepted_draft_tokens=0,
            accepted_draft_spans=0,
            rejected_candidates=0,
            prompt_tokens=int(native_metrics.get("prompt_tokens") or len(prompt_tokens)),
            prompt_eval_tokens=int(
                native_metrics.get("prompt_eval_tokens") or len(prompt_tokens)
            ),
            cached_prompt_tokens=int(
                native_metrics.get("cached_prompt_tokens") or 0
            ),
            prompt_cache_namespace=(
                str(native_metrics["prompt_cache_namespace"])
                if native_metrics.get("prompt_cache_namespace") is not None
                else None
            ),
            prompt_eval_seconds=float(
                native_metrics.get("prompt_eval_seconds") or 0.0
            ),
            generation_seconds=float(
                native_metrics.get("generation_seconds") or 0.0
            ),
            time_to_first_token_seconds=native_metrics.get(
                "time_to_first_token_seconds"
            ),
        )
        text = truncate_at_stop_strings(self.service.decode(tokens), stop_strings)
        return AcceleratorResult(text=text, tokens=tokens, stats=stats)


def resolve_context(context: Optional[Union[Iterable[str], str]], *, max_chars: int = 200_000) -> list[str]:
    texts: list[str] = []
    remaining = max(0, max_chars)
    literal = isinstance(context, LiteralContext)
    for item in _items(context):
        if remaining <= 0:
            break
        try:
            path = Path(item).expanduser()
            is_path = not literal and path.exists()
        except (OSError, ValueError):
            is_path = False
        chunks = read_context_paths([str(path)], max_chars=remaining) if is_path else [item]
        for chunk in chunks:
            if remaining <= 0:
                break
            excerpt = chunk[:remaining]
            texts.append(excerpt)
            remaining -= len(excerpt)
    return texts


def read_context_paths(paths: Optional[Union[Iterable[str], str]], *, max_chars: int = 200_000) -> list[str]:
    texts: list[str] = []
    remaining = max(0, max_chars)
    for item in _items(paths):
        if remaining <= 0:
            break
        path = Path(item).expanduser()
        for file_path in _iter_text_files(path):
            if remaining <= 0:
                break
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            if not text:
                continue
            excerpt = text[:remaining]
            texts.append(f"\n\n# file: {file_path}\n{excerpt}")
            remaining -= len(excerpt)
    return texts


def _items(value: Optional[Union[Iterable[str], str]]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _iter_text_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        if path.suffix.lower() in TEXT_SUFFIXES or path.suffix == "":
            yield path
        return
    if not path.is_dir():
        return
    for item in sorted(path.rglob("*")):
        if any(part in SKIP_DIRS for part in item.parts):
            continue
        if item.is_file() and item.suffix.lower() in TEXT_SUFFIXES:
            yield item


CHAT_STOP_STRINGS = ("<|im_end|>", "<|endoftext|>")
GENERIC_STOP_STRINGS = (
    *CHAT_STOP_STRINGS,
    "</s>",
    "\nUser:",
    "\nuser:",
    "\nAssistant:",
    "\nassistant:",
)


def service_stop_token_ids(service) -> Tuple[Token, ...]:
    tokenizer = getattr(service, "tokenizer", None)
    if tokenizer is None:
        return ()

    ids: set[int] = set()
    for value in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
    ):
        add_token_id(ids, value)
    add_token_id(ids, getattr(tokenizer, "eos_token_ids", None))
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if callable(convert):
        for token in ("<|im_end|>", "<|endoftext|>", "</s>"):
            try:
                token_id = convert(token)
            except Exception:
                continue
            if token_id is not None and token_id != unk_id:
                add_token_id(ids, token_id)
    return tuple(sorted(ids))


def add_token_id(ids: set[int], value) -> None:
    if value is None:
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            add_token_id(ids, item)
        return
    try:
        ids.add(int(value))
    except (TypeError, ValueError):
        return


def truncate_at_stop_strings(text: str, stop_strings: Optional[Iterable[str]]) -> str:
    if not stop_strings:
        return text
    end = len(text)
    for stop in stop_strings:
        if not stop:
            continue
        index = text.find(stop)
        if index >= 0:
            end = min(end, index)
    return text[:end]


def clean_chat_response(text: str) -> str:
    text = text.strip()
    for prefix in ("Assistant:", "assistant:"):
        while text.startswith(prefix):
            text = text[len(prefix) :].lstrip()
    return text


class ChatTextStreamer:
    def __init__(self, emit: Callable[[str], None], stop_strings: Iterable[str]) -> None:
        self.emit = emit
        self.stop_strings = tuple(stop for stop in stop_strings if stop)
        self.prefixes = ("Assistant:", "assistant:")
        self.buffer = ""
        self.started = False
        self.stopped = False

    def push(self, text: str) -> None:
        if self.stopped or not text:
            return
        self.buffer += text
        self._strip_leading_role_prefix()
        if not self.started:
            return
        self._emit_safe_text()

    def finish(self) -> None:
        if self.stopped:
            return
        self._strip_leading_role_prefix(force=True)
        final = truncate_at_stop_strings(self.buffer, self.stop_strings)
        if final:
            self.emit(final)
        self.buffer = ""

    def _strip_leading_role_prefix(self, *, force: bool = False) -> None:
        if self.started:
            return
        stripped = self.buffer.lstrip()
        for prefix in self.prefixes:
            if stripped.startswith(prefix):
                self.buffer = stripped[len(prefix) :].lstrip()
                self.started = True
                return
        if not force and any(prefix.startswith(stripped) for prefix in self.prefixes):
            return
        self.buffer = stripped
        self.started = True

    def _emit_safe_text(self) -> None:
        stop_index = first_stop_index(self.buffer, self.stop_strings)
        if stop_index is not None:
            if stop_index > 0:
                self.emit(self.buffer[:stop_index])
            self.buffer = ""
            self.stopped = True
            return

        keep = trailing_stop_prefix_length(self.buffer, self.stop_strings)
        safe_len = len(self.buffer) - keep
        if safe_len <= 0:
            return
        self.emit(self.buffer[:safe_len])
        self.buffer = self.buffer[safe_len:]


def trailing_stop_prefix_length(text: str, stop_strings: Iterable[str]) -> int:
    longest = 0
    for stop in stop_strings:
        upper = min(len(text), max(0, len(stop) - 1))
        for length in range(upper, 0, -1):
            if text.endswith(stop[:length]):
                longest = max(longest, length)
                break
    return longest


class StopStringFilter:
    """Cut streamed text at the first stop string, holding back partial matches."""

    def __init__(self, stop_strings: Optional[Iterable[str]]) -> None:
        self.stop_strings = tuple(stop for stop in stop_strings or () if stop)
        self.buffer = ""
        self.stopped = False

    def feed(self, text: str, *, final: bool = False) -> str:
        if self.stopped or not self.stop_strings:
            return "" if self.stopped else text
        self.buffer += text
        stop_index = first_stop_index(self.buffer, self.stop_strings)
        if stop_index is not None:
            ready, self.buffer, self.stopped = self.buffer[:stop_index], "", True
            return ready
        keep = 0 if final else trailing_stop_prefix_length(self.buffer, self.stop_strings)
        ready = self.buffer[: len(self.buffer) - keep]
        self.buffer = self.buffer[len(ready) :]
        return ready


class TokenTextStreamer:
    def __init__(self, service, emit: Callable[[str], None]) -> None:
        self.service = service
        self.emit = emit
        self.tokens: list[Token] = []
        self.emitted_text = ""
        self.detokenizer = self._make_detokenizer()

    def __call__(self, tokens: Tuple[Token, ...]) -> None:
        if self.detokenizer is not None:
            for token in tokens:
                self.detokenizer.add_token(int(token))
                segment = str(self.detokenizer.last_segment or "")
                if segment:
                    self.emit(segment)
            return

        self.tokens.extend(int(token) for token in tokens)
        text = self.service.decode(self.tokens)
        segment = text[len(self.emitted_text) :]
        if segment:
            self.emit(segment)
        self.emitted_text = text

    def finish(self) -> None:
        if self.detokenizer is None:
            return
        self.detokenizer.finalize()
        segment = str(self.detokenizer.last_segment or "")
        if segment:
            self.emit(segment)

    def _make_detokenizer(self):
        tokenizer = getattr(self.service, "tokenizer", None)
        if tokenizer is None:
            return None
        try:
            detokenizer = tokenizer.detokenizer
            detokenizer.reset()
            return detokenizer
        except (AttributeError, TypeError):
            return None


def first_stop_index(text: str, stop_strings: Iterable[str]) -> Optional[int]:
    indexes = [text.find(stop) for stop in stop_strings if stop and text.find(stop) >= 0]
    if not indexes:
        return None
    return min(indexes)
