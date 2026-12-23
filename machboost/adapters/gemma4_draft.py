"""Google's draft models for Gemma 4, driven by MachBoost's own decode loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.cache import BufferedRotatingKVCache, RotatingKVCache
from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
from mlx_vlm.speculative.mtp import _mtp_shared_kv_from_prompt_cache

from ..drafting import MAX_GUESSES


# The published weights are 16-bit. Reading them for every guess costs more than
# a smaller copy loses in accuracy, and wrong guesses never reach the answer.
DRAFT_BITS = 4
DRAFT_GROUP_SIZE = 64
# Extra room in sliding-window caches, so rejected guesses can be taken back.
ROLLBACK_TOKENS = 64


class _OneByOneAttention(nn.Module):
    """Attend from each checked token as if it were decoded alone.

    MLX has no fast kernel for a few queries at this layer's width, and the one it
    falls back to rounds differently from a normal step. This is faster on long
    prompts and gives exactly the numbers a normal step gives.
    """

    def __init__(self, attention: nn.Module) -> None:
        super().__init__()
        self.attention = attention

    def __call__(self, x: Any, mask: Any = None, cache: Any = None, **options: Any) -> Any:
        length = x.shape[1]
        if not 1 < length <= MAX_GUESSES + 1 or not isinstance(mask, str):
            return self.attention(x, mask, cache, **options)
        outputs = []
        for index in range(length):
            output, state, offset = self.attention(
                x[:, index : index + 1], None, cache, **options
            )
            outputs.append(output)
        return mx.concatenate(outputs, axis=1), state, offset


class Gemma4DraftModel:
    """Guess from the main model's last hidden state and its attention cache."""

    def __init__(self, target: Any, drafter: Any) -> None:
        self._target = target
        self._drafter = drafter
        for layer in target.model.layers:
            if layer.layer_type == "full_attention":
                layer.self_attn = _OneByOneAttention(layer.self_attn)
        drafter.reset(target)
        self._caches: list[Any] = []
        self._hidden: Any = None
        self._evaluated = 0

    @classmethod
    def load(cls, path: Path, target: Any) -> "Gemma4DraftModel":
        drafter, kind = load_drafter(str(path))
        validate_drafter_compatibility(target, drafter, kind)
        if kind != "mtp":
            raise ValueError(f"{kind} draft models are not supported here")
        nn.quantize(drafter, group_size=DRAFT_GROUP_SIZE, bits=DRAFT_BITS)
        mx.eval(drafter.parameters())
        return cls(target, drafter)

    def begin(self, caches: Sequence[Any]) -> None:
        self._caches = [self._with_rollback(cache.extract(0)) for cache in caches]

    def propose(self, token: int, count: int) -> Any:
        position = self._caches[0].offset
        self._drafter.set_shared_kv(
            _mtp_shared_kv_from_prompt_cache(self._target, self._caches),
            position,
            position=position - 1,
            kv_valid_len=position,
        )
        return self._drafter.draft_block(
            token, self._hidden, None, count + 1, lambda logits: mx.argmax(logits, axis=-1)
        )

    def evaluate(self, tokens: Any) -> Any:
        target = self._target
        hidden = target.model(tokens, cache=self._caches)
        self._evaluated = tokens.shape[1]
        self._hidden = hidden
        return target.logits_from_hidden(hidden)

    def keep(self, count: int) -> None:
        self._hidden = self._hidden[:, count - 1 : count]
        dropped = self._evaluated - count
        if dropped:
            for cache in self._caches:
                cache.trim(dropped)

    def end(self) -> list[Any]:
        caches, self._caches, self._hidden = self._caches, [], None
        return [self._without_rollback(cache) for cache in caches]

    def _with_rollback(self, cache: Any) -> Any:
        if isinstance(cache, RotatingKVCache):
            return BufferedRotatingKVCache.from_cache(cache, buffer_size=ROLLBACK_TOKENS)
        return cache

    def _without_rollback(self, cache: Any) -> Any:
        if not isinstance(cache, BufferedRotatingKVCache):
            return cache
        size = min(cache._idx, cache.max_size)
        plain = RotatingKVCache(cache.max_size)
        plain.keys = cache.keys[..., cache._idx - size : cache._idx, :]
        plain.values = cache.values[..., cache._idx - size : cache._idx, :]
        plain.offset, plain._idx = cache.offset, size
        return plain
