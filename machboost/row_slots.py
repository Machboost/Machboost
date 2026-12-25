"""Rows of an mlx-lm batch that outlive their replies.

mlx-lm keeps the memory of a batch in one block per layer, and a reply that ends or
starts makes it build that block anew. Here the row of a reply that ended stays where it
is, with nothing more to say, and the next reply is written into it: only the newcomer's
own memory is copied.
"""

from __future__ import annotations

import sys
from typing import Any, Sequence

# What mlx-lm's GenerationBatch keeps for each row, next to the memory of its layers.
ROW_LISTS = (
    "uids",
    "tokens",
    "samplers",
    "logits_processors",
    "max_tokens",
    "state_machines",
    "_token_context",
    "_num_tokens",
    "_matcher_states",
    "_next_logprobs",
)


class MLXRowSlots:
    """Row slots in batches whose layers are all mlx-lm's plain batch memory."""

    def __init__(self, generate: Any) -> None:
        self._plain = generate.BatchKVCache
        # No sequence ends it, so a row with this machine never reports an end.
        self._silent = generate.SequenceStateMachine()

    def keeps(self, batch: Any) -> bool:
        return self._slotted(batch)

    def vacate(self, batch: Any, rows: Sequence[int]) -> None:
        for row in rows:
            batch.uids[row] = None
            # The reply that ended keeps its own list of tokens.
            batch.tokens[row] = []
            batch.samplers[row] = None
            batch.logits_processors[row] = []
            batch.max_tokens[row] = sys.maxsize
            batch.state_machines[row] = self._silent
            batch._matcher_states[row] = self._silent.make_state()
            batch._num_tokens[row] = 0

    def fits(self, batch: Any, newcomer: Any) -> bool:
        if not (self._slotted(batch) and self._slotted(newcomer)):
            return False
        if len(batch.prompt_cache) != len(newcomer.prompt_cache):
            return False
        return all(
            theirs._idx <= mine._idx and self._row_shape(theirs) == self._row_shape(mine)
            for mine, theirs in zip(batch.prompt_cache, newcomer.prompt_cache)
        )

    def seat(self, batch: Any, rows: Sequence[int], newcomer: Any) -> None:
        moves = list(zip(rows, range(len(newcomer.uids))))
        for mine, theirs in zip(batch.prompt_cache, newcomer.prompt_cache):
            # Both are right-aligned: the newcomer's block ends where this one ends.
            length = theirs._idx
            start = mine._idx - length
            for row, source in moves:
                here = (slice(row, row + 1), slice(None), slice(start, mine._idx))
                there = (slice(source, source + 1), slice(None), slice(0, length))
                mine.keys[here] = theirs.keys[there]
                mine.values[here] = theirs.values[there]
                mine.left_padding[row] = theirs.left_padding[source] + start
                mine.offset[row] = theirs.offset[source]
        for row, source in moves:
            for name in ROW_LISTS:
                getattr(batch, name)[row] = getattr(newcomer, name)[source]
            batch._next_tokens[row] = newcomer._next_tokens[source]

    def slack(self, batch: Any, rows: Sequence[int]) -> int:
        if not self._slotted(batch):
            return 0
        return batch.prompt_cache[0]._idx - max(len(batch.tokens[row]) for row in rows)

    @staticmethod
    def _row_shape(layer: Any) -> tuple[Any, ...]:
        """What one token of one row looks like in a layer's memory."""
        (_, heads, _, key_size), value_size = layer.keys.shape, layer.values.shape[3]
        return heads, key_size, value_size, layer.keys.dtype

    def _slotted(self, batch: Any) -> bool:
        """Whether every row has its place in every list, and all memory is plain."""
        rows = len(batch.uids)
        return (
            bool(batch.prompt_cache)
            and all(
                type(layer) is self._plain and layer.keys is not None
                for layer in batch.prompt_cache
            )
            and all(len(getattr(batch, name)) == rows for name in ROW_LISTS)
            and batch._next_tokens is not None
        )
