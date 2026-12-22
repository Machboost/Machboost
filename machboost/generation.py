"""Fit a request's output limit to the space its prompt leaves in the context window."""
from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any, Iterable, Optional


CONTEXT_FIELDS = ("max_position_embeddings", "model_max_length", "max_sequence_length")
NESTED_CONFIGS = ("text_config", "language_config")
# Hugging Face uses extremely large integers to mean an unspecified context length.
UNSPECIFIED_CONTEXT = 100_000_000


class ContextWindowError(ValueError):
    """The prompt does not fit in the model's context window."""

    code = "context_length_exceeded"


def context_window(model: Any, tokenizer: Any) -> Optional[int]:
    """Return the model's context length, using the tokenizer only as a fallback."""
    return _smallest_limit((_value(model, "config"), _value(model, "args"))) or (
        _smallest_limit((tokenizer,))
    )


def output_token_limit(requested: int, *, model: Any, tokenizer: Any, prompt_tokens: int) -> int:
    if requested < -2:
        raise ValueError("max_tokens must be nonnegative or -1 (no output cap)")
    window = context_window(model, tokenizer)
    if window is None:
        return requested if requested >= 0 else sys.maxsize
    remaining = window - prompt_tokens
    if remaining < 0 or (remaining == 0 and requested != 0):
        raise ContextWindowError(
            f"prompt is too long: {prompt_tokens} tokens > {window} maximum. "
            "The prompt fills the model context window; shorten or summarize it."
        )
    return remaining if requested < 0 else min(requested, remaining)


def _smallest_limit(sources: Iterable[Any]) -> Optional[int]:
    found = []
    for source in tuple(sources):
        for candidate in (source, *(_value(source, name) for name in NESTED_CONFIGS)):
            for name in CONTEXT_FIELDS:
                limit = _value(candidate, name)
                if (
                    isinstance(limit, int)
                    and not isinstance(limit, bool)
                    and 0 < limit < UNSPECIFIED_CONTEXT
                ):
                    found.append(limit)
    return min(found) if found else None


def _value(source: Any, name: str) -> Any:
    # An MLX module is a dict of parameters whose configuration is an attribute.
    if isinstance(source, Mapping) and name in source:
        return source[name]
    return getattr(source, name, None)
