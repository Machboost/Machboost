"""Shared decoding for turns on vision-language models.

A vision model's language half is an ordinary decoder, so its turns can join the same
continuous batch that text models use. Pictures are read on their own first, for the
model types in ``batched_pictures``. On others, a turn with pictures still runs alone.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional

from machboost.batching import (
    BatchEngine,
    BatchRequest,
    MLXBatchBackend,
    PromptCacheSettings,
    ThinkingBudget,
)
from machboost.batched_pictures import PicturePrompt
from machboost.detokenizers import new_detokenizer
from machboost.guided import guide_for


GEMMA_TYPES = frozenset({"gemma3", "gemma3n", "gemma4"})
# What allows Gemma 4 to think in the prompt, and what starts and ends it in the reply.
GEMMA_THINKING = ("<|think|>", "<|channel>", "<channel|>")


@dataclass(frozen=True)
class GenerationRow:
    """The subset of mlx-vlm's streaming result that the adapter reads."""

    text: str
    token: Optional[int]
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    cached_tokens: int
    peak_memory: float = 0.0
    logprobs: Any = None
    finish_reason: Optional[str] = None
    accepted_draft_tokens: int = 0


class LanguageModelView:
    """Present a vision model's language half as a plain token decoder."""

    def __init__(self, model: Any) -> None:
        self._language_model = model.language_model
        layers = getattr(model.language_model, "layers", None)
        self.layers = model.language_model.model.layers if layers is None else layers
        _use_row_positions(self.layers)

    def __call__(self, inputs: Any, cache: Any = None, **options: Any) -> Any:
        output = self._language_model(inputs, cache=cache, **options)
        return getattr(output, "logits", output)

    def make_cache(self) -> list[Any]:
        return self._language_model.make_cache()

    def parameters(self) -> Any:
        return self._language_model.parameters()


def vision_batch_backend(model: Any, processor: Any, *, max_batch: int) -> MLXBatchBackend:
    tokenizer = getattr(processor, "tokenizer", processor)
    return MLXBatchBackend(
        SimpleNamespace(model=LanguageModelView(model), tokenizer=tokenizer),
        max_batch=max_batch,
    )


def stream_text_rows(
    engine: BatchEngine,
    model: Any,
    processor: Any,
    prompt: str,
    *,
    max_tokens: int,
    generation_options: dict[str, Any],
    prompt_cache: PromptCacheSettings,
    thinking_budget: Optional[int] = None,
    thinking_start_token: str = "<think>",
    thinking_end_token: str = "</think>",
    cancel_event: Optional[threading.Event] = None,
    clock: Callable[[], float] = time.perf_counter,
    detokenizer: Any = None,
    picture: Optional[PicturePrompt] = None,
) -> Iterator[GenerationRow]:
    tokenizer = getattr(processor, "tokenizer", processor)
    model_type = getattr(model.config, "model_type", "")
    prompt_ids = picture.tokens if picture is not None else tuple(
        tokenizer.encode(
            prompt,
            add_special_tokens=model_type not in GEMMA_TYPES
            or getattr(processor, "chat_template", None) is None,
        )
    )
    budget = None
    if thinking_budget is not None:
        start = tokenizer.encode(thinking_start_token, add_special_tokens=False)[-1]
        end = tokenizer.encode(thinking_end_token, add_special_tokens=False)[-1]
        if start in prompt_ids:
            budget = ThinkingBudget(
                limit=thinking_budget,
                end_token=end,
                start_token=(
                    tokenizer.encode(GEMMA_THINKING[1], add_special_tokens=False)[0]
                    if thinking_start_token == GEMMA_THINKING[0]
                    else None
                ),
            )
    stops = tuple(sorted(int(token) for token in tokenizer.stopping_criteria.eos_token_ids))
    request = BatchRequest(
        prompt=prompt_ids,
        max_tokens=max_tokens,
        stop_tokens=stops,
        generation_options=generation_options,
        prompt_cache=prompt_cache,
        thinking_budget=budget,
        guide=guide_for(tokenizer, generation_options, prompt_ids, stops),
        picture=picture,
    )
    if detokenizer is None:
        from mlx_vlm.tokenizer_utils import make_streaming_detokenizer

        detokenizer = new_detokenizer(processor, make_streaming_detokenizer)
    started = clock()
    first_at = started
    cached = count = guessed = 0
    token = None

    def row(text: str, finish_reason: Optional[str] = None) -> GenerationRow:
        prefill = max(first_at - started, 1e-9)
        decode = max(clock() - first_at, 1e-9)
        return GenerationRow(
            text=text,
            token=token,
            prompt_tokens=len(prompt_ids),
            generation_tokens=count,
            prompt_tps=len(prompt_ids) / prefill,
            generation_tps=count / decode,
            cached_tokens=cached,
            finish_reason=finish_reason,
            accepted_draft_tokens=guessed,
        )

    for event in engine.stream(request, cancel_event=cancel_event):
        if not count:
            first_at = clock()
            cached = event.cached_prompt_tokens
        token = event.token
        count += 1
        guessed += event.guessed
        if token in stops:
            detokenizer.finalize()
            yield row(detokenizer.last_segment, "stop")
            return
        detokenizer.add_token(token)
        yield row(detokenizer.last_segment)
    detokenizer.finalize()
    yield row(detokenizer.last_segment, "length")


class _RowPositionRoPE:
    """Eager RoPE that also accepts one position per batch row."""

    def __init__(self, rope: Any) -> None:
        self._rope = rope

    def __call__(self, values: Any, offset: Any = 0) -> Any:
        if getattr(offset, "ndim", 0) != 1:
            return self._rope(values, offset=offset)
        import mlx.core as mx
        from mlx_vlm.models.rope_utils import _eager_rope_apply

        rope = self._rope
        positions = mx.arange(values.shape[-2], dtype=mx.float32)[None]
        positions = (positions + offset.astype(mx.float32)[:, None]) * rope._scale
        angles = positions[:, None, :, None] * rope._frequencies
        angles = (
            mx.repeat(angles, 2, axis=-1)
            if rope.traditional
            else mx.concatenate([angles, angles], axis=-1)
        )
        return _eager_rope_apply(
            values,
            mx.cos(angles).astype(values.dtype),
            mx.sin(angles).astype(values.dtype),
            rope.dims,
            rope.traditional,
        )


def _use_row_positions(layers: Any) -> None:
    try:
        from mlx_vlm.models.rope_utils import EagerRoPE
    except ImportError:
        return
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if isinstance(getattr(attention, "rope", None), EagerRoPE):
            attention.rope = _RowPositionRoPE(attention.rope)
