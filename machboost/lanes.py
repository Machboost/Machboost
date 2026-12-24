"""Batch requests of similar length together, and very different ones apart.

mlx-lm keeps every request of a batch in one block of memory that is as long as the
longest of them. One long conversation next to six short chats then takes the memory of
seven long ones, copying it stops every reply for more than a second, and each token
reads through the padding. Lanes are separate batches inside one generator: a request
joins a lane when little padding would be added, and opens a new one otherwise.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional, Protocol, Sequence


class LanePolicy(Protocol):
    """Decides which requests share a lane."""

    def cost(self, lane: Any, newcomer: Any) -> Optional[int]:
        """Bytes of padding if the newcomer joins, or None when it must not."""


class PaddingBudget:
    """Allow a lane at most this many bytes of padding."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes

    def cost(self, lane: Any, newcomer: Any) -> Optional[int]:
        lengths = [len(tokens) for batch in (lane, newcomer) for tokens in batch.tokens]
        padding = max(lengths) * len(lengths) - sum(lengths)
        size = padding * max(_bytes_per_token(lane), _bytes_per_token(newcomer))
        return int(size) if size <= self.max_bytes else None


class GenerationLanes:
    """Replies being written. Stands in for mlx-lm's GenerationBatch."""

    def __init__(self, policy: LanePolicy, new_lane: Callable[[], Any]) -> None:
        self._policy = policy
        self._new_lane = new_lane
        self.lanes: list[Any] = []

    def __len__(self) -> int:
        return sum(len(lane) for lane in self.lanes)

    @property
    def uids(self) -> list[int]:
        return [uid for lane in self.lanes for uid in lane.uids]

    @property
    def tokens(self) -> list[list[int]]:
        return [tokens for lane in self.lanes for tokens in lane.tokens]

    @property
    def prompt_cache(self) -> list[Any]:
        return [layer for lane in self.lanes for layer in lane.prompt_cache]

    def only(self) -> Any:
        """The one lane in use, for work that serves a single request."""
        (lane,) = self.lanes
        return lane

    def next(self) -> list[Any]:
        responses = [response for lane in self.lanes for response in lane.next()]
        self._drop_empty()
        return responses

    def extend(self, started: "StartedReplies") -> None:
        for batch in started.batches:
            lane = _best_lane(self._policy, self.lanes, batch)
            if lane is None:
                lane = self._new_lane()
                self.lanes.append(lane)
            lane.extend(batch)

    def filter(self, keep: Sequence[int]) -> None:
        for lane, rows in _rows_by_lane(self.lanes, keep):
            if len(rows) < len(lane):
                lane.filter(rows)
        self._drop_empty()

    def extract_cache(self, index: int) -> list[Any]:
        ((lane, (row,)),) = [
            found for found in _rows_by_lane(self.lanes, [index]) if found[1]
        ]
        return lane.extract_cache(row)

    def _drop_empty(self) -> None:
        self.lanes = [lane for lane in self.lanes if len(lane)]


class StartedReplies:
    """Replies that leave prompt reading together, in the order they were asked for."""

    def __init__(self, uids: list[int], batches: list[Any]) -> None:
        self.uids = uids
        self.batches = batches


class PromptLanes:
    """Prompts being read. Stands in for mlx-lm's PromptProcessingBatch.

    The generator matches its own list of prompts to this one by position, so the order
    of arrival is kept here whatever lane a prompt is in.
    """

    def __init__(self, policy: LanePolicy, lanes: Iterable[Any] = ()) -> None:
        self._policy = policy
        self.lanes = list(lanes)
        self.uids = [uid for lane in self.lanes for uid in lane.uids]

    def __len__(self) -> int:
        return len(self.uids)

    @property
    def tokens(self) -> list[list[int]]:
        tokens = {
            uid: row for lane in self.lanes for uid, row in zip(lane.uids, lane.tokens)
        }
        return [tokens[uid] for uid in self.uids]

    @property
    def prompt_cache(self) -> list[Any]:
        return [layer for lane in self.lanes for layer in lane.prompt_cache]

    def extend(self, other: "PromptLanes") -> None:
        for batch in other.lanes:
            self.uids.extend(batch.uids)
            lane = _best_lane(self._policy, self.lanes, batch)
            if lane is None:
                self.lanes.append(batch)
            else:
                lane.extend(batch)

    def prompt(self, tokens: Sequence[list[int]]) -> None:
        by_uid = dict(zip(self.uids, tokens))
        for lane in self.lanes:
            rows = [by_uid[uid] for uid in lane.uids]
            if any(rows):
                lane.prompt(rows)

    def split(self, indices: Sequence[int]) -> "PromptLanes":
        """Take these prompts out, in this order."""
        uids = [self.uids[index] for index in indices]
        leaving = set(uids)
        taken, kept = [], []
        for lane in self.lanes:
            rows = [row for row, uid in enumerate(lane.uids) if uid in leaving]
            if len(rows) == len(lane):
                taken.append(lane)
                continue
            if rows:
                taken.append(lane.split(rows))
            kept.append(lane)
        self.lanes = kept
        self.uids = [uid for uid in self.uids if uid not in leaving]
        result = PromptLanes(self._policy, taken)
        result.uids = uids
        return result

    def generate(self, last_tokens: Sequence[list[int]]) -> StartedReplies:
        by_uid = dict(zip(self.uids, last_tokens))
        return StartedReplies(
            self.uids,
            [lane.generate([by_uid[uid] for uid in lane.uids]) for lane in self.lanes],
        )

    def filter(self, keep: Sequence[int]) -> None:
        self.uids = [self.uids[index] for index in keep]
        staying = set(self.uids)
        for lane in self.lanes:
            rows = [row for row, uid in enumerate(lane.uids) if uid in staying]
            if len(rows) < len(lane):
                lane.filter(rows)
        self.lanes = [lane for lane in self.lanes if len(lane)]

    def extract_cache(self, index: int) -> list[Any]:
        uid = self.uids[index]
        (lane,) = [lane for lane in self.lanes if uid in lane.uids]
        return lane.extract_cache(lane.uids.index(uid))


def laned_generator(
    generate: Any,
    model: Any,
    *,
    reply_policy: LanePolicy,
    prompt_policy: LanePolicy,
    new_reply_lane: Callable[[], Any],
    **options: Any,
) -> Any:
    """Create an mlx-lm BatchGenerator that keeps its requests in lanes."""

    class LanedBatchGenerator(generate.BatchGenerator):
        def _make_batch(self, count: int) -> PromptLanes:
            prompts = PromptLanes(prompt_policy)
            for _ in range(count):
                # One at a time: a joint batch would already share one block of memory.
                prompts.extend(PromptLanes(prompt_policy, [super()._make_batch(1)]))
            return prompts

    generator = LanedBatchGenerator(model, **options)
    generator._generation_batch = GenerationLanes(reply_policy, new_reply_lane)
    generator._prompt_batch = PromptLanes(prompt_policy)
    return generator


def _best_lane(policy: LanePolicy, lanes: Sequence[Any], newcomer: Any) -> Optional[Any]:
    costs = [(policy.cost(lane, newcomer), index) for index, lane in enumerate(lanes)]
    allowed = [(cost, index) for cost, index in costs if cost is not None]
    return lanes[min(allowed)[1]] if allowed else None


def _rows_by_lane(
    lanes: Sequence[Any], indices: Sequence[int]
) -> list[tuple[Any, list[int]]]:
    """Turn positions in the whole list into positions inside each lane."""
    result, start = [], 0
    for lane in lanes:
        end = start + len(lane)
        result.append((lane, [index - start for index in indices if start <= index < end]))
        start = end
    return result


def _bytes_per_token(batch: Any) -> float:
    longest = max((len(tokens) for tokens in batch.tokens), default=0)
    if not longest:
        return 0.0
    return sum(layer.nbytes for layer in batch.prompt_cache) / (longest * len(batch.tokens))
