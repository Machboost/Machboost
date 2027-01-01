"""Keep a reply within a JSON schema while the model writes it.

Checking a finished reply only tells that it is wrong. Here every token that would break
the schema is ruled out before the model chooses, so the reply cannot be wrong. What a
model thinks before its answer is left alone.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import threading
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

LOGGER = logging.getLogger(__name__)
# Where a thought starts. Only models that were asked to think may write one.
THOUGHT_OPENERS = ("<think>", "<|channel>", "<|START_THINKING|>")
THOUGHT_CLOSERS = ("</think>", "<channel|>", "<|END_THINKING|>")
# Some models name the reader of every message in a header, which ends like this.
HEADER_END = "<|message|>"
ANSWER_HEADERS = ("final<|message|>", "to=user<|message|>")
# How much of the prompt's end, and of the reply so far, can hold such a marker.
MARKER_TOKENS = 24
MARKER_CHARS = 64
# Models lay out JSON in their own way. Made to write it compactly, a small one went on
# with its lists forever in 8 of 49 answers, and in 1 when it could choose.
LAYOUT = {"whitespace_flexible": True}
ANY_OBJECT = {"type": "object"}


# The name of an OutputFormat among a request's generation options.
OUTPUT_FORMAT = "output_format"


@dataclass(frozen=True)
class OutputFormat:
    """What a reply has to look like: a JSON schema, or "json" for any object."""

    schema: Any
    thinking: bool = False

    def grammar(self) -> str:
        schema = ANY_OBJECT if self.schema == "json" else closed_objects(self.schema)
        return json.dumps({**schema, "x-guidance": LAYOUT})


def can_follow(output: OutputFormat) -> bool:
    """Whether replies can be kept within this format, whatever the model."""
    try:
        from llguidance import LLMatcher

        return not LLMatcher.validate_grammar(LLMatcher.grammar_from_json_schema(output.grammar()))
    except (ImportError, TypeError, ValueError):
        return False


class TokenRules(Protocol):
    """Knows which tokens may come next."""

    def allowed(self) -> Any:
        """One bit for each token, packed into 32-bit words."""

    def accept(self, token: int) -> bool:
        """Go on with a token. False if there is nothing to follow any more."""

    def restart(self) -> None:
        """Forget the reply so far."""


class ReplyGuide:
    """A logits processor for one reply. It is called once for every token of it."""

    def __init__(
        self,
        rules: TokenRules,
        *,
        mask: Callable[[Any, Any], Any],
        decode: Callable[[int], str],
        waits: bool = False,
        openers: Sequence[int] = (),
        markers: Sequence[str] = (*THOUGHT_CLOSERS, *ANSWER_HEADERS),
    ) -> None:
        self._rules = rules
        self._mask = mask
        self._decode = decode
        self._beginning = (waits, tuple(openers))
        self._markers = tuple(markers)
        self.restart()

    def restart(self, written: Sequence[int] = ()) -> None:
        """Start the reply again, or go on after the part of it that was written."""
        self._rules.restart()
        self._waits, self._openers = self._beginning
        self._recent = ""
        self._done = False
        self._started = False
        for token in written:
            self._read(token)

    def __call__(self, tokens: Any, logits: Any) -> Any:
        if self._done:
            return logits
        if self._started:
            self._read(int(tokens.reshape(-1)[-1].item()))
        self._started = True
        if self._waits or self._done:
            return logits
        words = self._rules.allowed()
        for token in self._openers:
            words[token // 32] |= 1 << (token % 32)
        return self._mask(logits, words)

    def _read(self, token: int) -> None:
        openers, self._openers = self._openers, ()
        if self._waits:
            self._recent = (self._recent + self._decode(token))[-MARKER_CHARS:]
            self._waits = not self._recent.endswith(self._markers)
        elif token in openers:
            self._waits = True
        else:
            self._done = self._done or not self._rules.accept(token)


class GuideFactory(Protocol):
    def guide(
        self, output: OutputFormat, prompt: Sequence[int], stop_tokens: Sequence[int]
    ) -> Optional[ReplyGuide]:
        """A guide for one reply, or None if this schema or model cannot be guided."""


class LLGuidanceFactory:
    """Guides for the replies of one tokenizer, which is expensive to read."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._vocabularies: dict[tuple[int, ...], Any] = {}
        self._lock = threading.Lock()

    def guide(
        self, output: OutputFormat, prompt: Sequence[int], stop_tokens: Sequence[int]
    ) -> Optional[ReplyGuide]:
        try:
            rules = _GrammarRules(self._vocabulary(stop_tokens), output.grammar(), stop_tokens)
        except (ImportError, TypeError, ValueError) as exc:
            LOGGER.warning("this reply is only checked once it is finished: %s", exc)
            return None
        tail = self._tokenizer.decode(list(prompt[-MARKER_TOKENS:]), skip_special_tokens=False)
        opened = max(tail.rfind(marker) for marker in THOUGHT_OPENERS)
        closed = max(tail.rfind(marker) for marker in THOUGHT_CLOSERS)
        headers = self._token(HEADER_END) is not None and not tail.rstrip().endswith(HEADER_END)
        openers = [self._token(marker) for marker in THOUGHT_OPENERS] if output.thinking else ()
        return ReplyGuide(
            rules,
            mask=mlx_mask,
            decode=lambda token: self._tokenizer.decode([token], skip_special_tokens=False),
            waits=headers or opened > closed,
            openers=[token for token in openers if token is not None],
            markers=ANSWER_HEADERS if headers else THOUGHT_CLOSERS,
        )

    def _vocabulary(self, stop_tokens: Sequence[int]) -> Any:
        from llguidance.hf import from_tokenizer

        ends = tuple(sorted(int(token) for token in stop_tokens))
        with self._lock:
            if ends not in self._vocabularies:
                self._vocabularies[ends] = from_tokenizer(
                    self._tokenizer, eos_token=list(ends) or None
                )
            return self._vocabularies[ends]

    def _token(self, text: str) -> Optional[int]:
        return self._tokenizer.get_vocab().get(text)


class _GrammarRules:
    def __init__(self, vocabulary: Any, schema: str, stop_tokens: Sequence[int]) -> None:
        from llguidance import LLMatcher
        from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

        self._matcher = LLMatcher(vocabulary, LLMatcher.grammar_from_json_schema(schema))
        if error := self._matcher.get_error():
            raise ValueError(error)
        self._stops = frozenset(stop_tokens)
        self._words = allocate_token_bitmask(1, vocabulary.vocab_size)
        self._fill = fill_next_token_bitmask

    def allowed(self) -> Any:
        # Once the JSON is complete, this leaves only the tokens that end the reply.
        self._fill(self._matcher, self._words, 0)
        return self._words[0].view("uint32")

    def restart(self) -> None:
        self._matcher.reset()

    def accept(self, token: int) -> bool:
        # The engine looks one token past the end. What comes there is never used.
        return token not in self._stops and self._matcher.consume_token(token)


_FACTORY = "_machboost_guides"


def guide_for(
    tokenizer: Any,
    options: Optional[Mapping[str, Any]],
    prompt: Sequence[int],
    stop_tokens: Sequence[int],
) -> Optional[ReplyGuide]:
    """The guide that a request's generation options ask for, if any."""
    output = (options or {}).get(OUTPUT_FORMAT)
    return None if output is None else guide_factory(tokenizer).guide(output, prompt, stop_tokens)


def guide_factory(tokenizer: Any) -> GuideFactory:
    """The factory of a tokenizer. It lives as long as the tokenizer does."""
    # mlx-lm wraps the tokenizer that knows the vocabulary. That one has an inner one too.
    inner = getattr(tokenizer, "_tokenizer", None)
    if hasattr(inner, "backend_tokenizer"):
        tokenizer = inner
    factory = getattr(tokenizer, _FACTORY, None)
    if factory is None:
        factory = LLGuidanceFactory(tokenizer)
        setattr(tokenizer, _FACTORY, factory)
    return factory


def mlx_mask(logits: Any, words: Any) -> Any:
    """Rule out every token whose bit is not set."""
    import mlx.core as mx

    tokens = mx.arange(logits.shape[-1], dtype=mx.uint32)
    packed = mx.array(words)
    known = tokens < packed.size * 32
    bits = packed[mx.minimum(tokens >> 5, packed.size - 1)] >> (tokens & 31)
    return mx.where(known & ((bits & 1) == 1), logits, mx.array(-mx.inf, logits.dtype))


def closed_objects(schema: Any, *, combined: bool = False) -> Any:
    """Allow no properties besides the named ones, unless a schema says otherwise.

    JSON Schema allows any, which lets a small model go on inventing them. Parts that are
    combined with others stay open, because each would forbid what the others name.
    """
    if not isinstance(schema, Mapping):
        return schema
    mixed = combined or any(key in schema for key in ("allOf", "anyOf", "oneOf", "$ref", "if"))
    result = dict(schema)
    for key in ("properties", "$defs", "definitions"):
        if isinstance(schema.get(key), Mapping):
            result[key] = {name: closed_objects(part) for name, part in schema[key].items()}
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), Mapping):
            result[key] = closed_objects(schema[key])
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if isinstance(schema.get(key), list):
            inside = key == "allOf" or (key != "prefixItems" and "properties" in schema)
            result[key] = [closed_objects(part, combined=inside) for part in schema[key]]
    if "properties" in schema and not mixed:
        if not any(key in schema for key in ("patternProperties", "unevaluatedProperties")):
            result.setdefault("additionalProperties", False)
    return result
