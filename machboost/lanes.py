"""Batch requests of similar length together, and very different ones apart.

mlx-lm keeps every request of a batch in one block of memory that is as long as the
longest of them. One long conversation next to six short chats then takes the memory of
seven long ones, copying it stops every reply for more than a second, and each token
reads through the padding. Lanes are separate batches inside one generator: a request
joins a lane when little padding would be added, and opens a new one otherwise.
"""

from __future__ import annotations

import sys
import time
from typing import (
    Any,
    Callable,
    Collection,
    Iterable,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
)

from machboost.prompt_end import PromptEnd


# How often long runs of steps give unused buffers back, as mlx-lm does.
POOL_TRIM_STEPS = 512
# How many steps a lane computes the rows of ended replies, waiting for newcomers.
VACANCY_STEPS = 16
# Rows that are taken over never shorten a lane, so the room in front of its longest
# reply grows with every step. At this many tokens the lane is cut back to its replies.
SLACK_TOKENS = 256

# mlx-lm describes a prompt being read as [parts, tokens read, tokens in all]. Lanes add
# whose prompt it is, to check that both lists still agree.
UID = 3


class PromptState(NamedTuple):
    """A prompt that is waiting for its answer to start."""

    uid: int
    # Tokens before its last one, which starts the answer. Zero means it is ready.
    unread: int
    waited_seconds: float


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


class RowSlots(Protocol):
    """Moves replies in and out of the rows of a batch without copying the other rows."""

    def keeps(self, batch: Any) -> bool:
        """Whether the rows of ended replies can stay in this batch."""

    def vacate(self, batch: Any, rows: Sequence[int]) -> None:
        """Leave the rows in place, with nothing more to say."""

    def fits(self, batch: Any, newcomer: Any) -> bool:
        """Whether the newcomer's replies can take over rows of the batch."""

    def seat(self, batch: Any, rows: Sequence[int], newcomer: Any) -> None:
        """Put the newcomer's replies into these rows."""

    def slack(self, batch: Any, rows: Sequence[int]) -> int:
        """Tokens of room in front of the longest of these rows, which no reply uses."""


class SlottedLane:
    """A lane that keeps the rows of ended replies for the newcomers after them.

    Dropping a row from mlx-lm's batch copies the memory of every other reply, and so
    does adding one. A reply that takes over a row copies only its own memory. Until
    then the row is computed for nothing, so it is kept for a few steps only, and not
    at all when most of the lane has ended.

    While ``keep_ended_rows`` is set on the batch, the batch must leave ended rows alone.
    """

    def __init__(
        self,
        batch: Any,
        slots: RowSlots,
        patience: int = VACANCY_STEPS,
        max_slack: int = SLACK_TOKENS,
    ) -> None:
        batch.keep_ended_rows = True
        self._batch = batch
        self._slots = slots
        self._patience = patience
        self._max_slack = max_slack
        self._vacant: list[int] = []
        self._waited = 0

    def __len__(self) -> int:
        return len(self._batch) - len(self._vacant)

    @property
    def uids(self) -> list[int]:
        return [self._batch.uids[row] for row in self._rows()]

    @property
    def tokens(self) -> list[list[int]]:
        return [self._batch.tokens[row] for row in self._rows()]

    @property
    def prompt_cache(self) -> list[Any]:
        return self._batch.prompt_cache

    def next(self) -> list[Any]:
        rows = self._rows()
        responses = self._batch.next()
        ended = [row for row in rows if responses[row].finish_reason is not None]
        if ended:
            self._leave(ended)
        elif self._vacant:
            self._waited += 1
            if self._waited >= self._patience:
                self.settled()
        staying = self._rows()
        if staying and self._slots.slack(self._batch, staying) >= self._max_slack:
            self._close_ranks()
        return [responses[row] for row in rows]

    def extend(self, newcomer: Any) -> None:
        rows = self._vacant[: len(newcomer)]
        if len(rows) == len(newcomer) and self._slots.fits(self._batch, newcomer):
            self._slots.seat(self._batch, rows, newcomer)
            self._vacant = self._vacant[len(rows) :]
            if not self._vacant:
                self._waited = 0
        else:
            self.settled().extend(newcomer)

    def filter(self, keep: Sequence[int]) -> None:
        rows = self._rows()
        staying = {rows[index] for index in keep}
        self._leave([row for row in rows if row not in staying])

    def extract_cache(self, index: int) -> Any:
        return self._batch.extract_cache(self._rows()[index])

    def settled(self) -> Any:
        """Close ranks, and return the batch with only the replies that are running."""
        if self._vacant:
            self._close_ranks()
        return self._batch

    def _close_ranks(self) -> None:
        self._batch.filter(self._rows())
        self._vacant = []
        self._waited = 0

    def _rows(self) -> list[int]:
        vacant = set(self._vacant)
        return [row for row in range(len(self._batch)) if row not in vacant]

    def _leave(self, rows: Sequence[int]) -> None:
        vacant = sorted({*self._vacant, *rows})
        staying = len(self._batch) - len(vacant)
        worth_keeping = 0 < len(vacant) <= staying and self._slots.keeps(self._batch)
        if worth_keeping:
            self._slots.vacate(self._batch, rows)
        self._vacant = vacant
        if not worth_keeping:
            self.settled()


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
        return lane.settled()

    def next(self) -> list[Any]:
        responses = [response for lane in self.lanes for response in lane.next()]
        self._drop_empty()
        return responses

    def extend(self, started: "StartedReplies") -> None:
        for batch in started.batches:
            lane = self._fullest_lane(batch)
            if lane is None:
                lane = self._new_lane()
                self.lanes.append(lane)
            lane.extend(batch)

    def _fullest_lane(self, newcomer: Any) -> Optional[Any]:
        """The lane with the most replies that can afford the newcomer.

        Every lane costs a pass over the model at each step, so newcomers do not keep
        a small lane alive: it empties as its replies end.
        """
        allowed = [
            (len(lane), -cost, index)
            for index, lane in enumerate(self.lanes)
            if (cost := self._policy.cost(lane, newcomer)) is not None
        ]
        return self.lanes[max(allowed)[2]] if allowed else None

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


def _with_processor_lists(prompts: Any) -> Any:
    """mlx-lm notes None for a prompt without processors, and then fails to go through it
    once another reply in the batch has some."""
    prompts.logits_processors = [row or [] for row in prompts.logits_processors]
    return prompts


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

    def __init__(
        self, policy: LanePolicy, lanes: Iterable[Any] = (), *, alone: bool = False
    ) -> None:
        self._policy = policy
        self.lanes = list(lanes)
        self.uids = [uid for lane in self.lanes for uid in lane.uids]
        # Prompts that keep a lane to themselves, so they can be read on their own.
        self._alone = set(self.uids) if alone else set()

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
        self._alone |= other._alone
        # The order of arrival, which is not the order of the lanes.
        self.uids.extend(other.uids)
        for batch in other.lanes:
            shared = [lane for lane in self.lanes if not self._alone & set(lane.uids)]
            lane = None
            if not self._alone & set(batch.uids):
                lane = _best_lane(self._policy, shared, batch)
            if lane is None:
                self.lanes.append(batch)
            else:
                lane.extend(batch)

    def restore(self, held: "PromptLanes") -> None:
        """Put back prompts that were taken out for one step, each in its own lane."""
        self.lanes.extend(held.lanes)
        self.uids.extend(held.uids)
        self._alone |= held._alone

    def read(
        self, tokens: Sequence[list[int]], ending: Collection[int], end: PromptEnd
    ) -> StartedReplies:
        """Read these tokens, and start the replies of the prompts that end with them."""
        by_uid = dict(zip(self.uids, tokens))
        batches, kept = [], []
        for lane in self.lanes:
            chunks = [by_uid[uid] for uid in lane.uids]
            rows = [row for row, uid in enumerate(lane.uids) if uid in ending]
            if not rows:
                if any(chunks):
                    lane.prompt(chunks)
                kept.append(lane)
                continue
            scores = end.read(lane, chunks, rows)
            last = [chunks[row][-1] for row in rows]
            if len(rows) < len(lane):
                kept.append(lane)
                lane = lane.split(rows)
            batches.append(end.start(_with_processor_lists(lane), scores, last))
        self.lanes = kept
        started = [uid for uid in self.uids if uid in ending]
        self.uids = [uid for uid in self.uids if uid not in ending]
        self._alone -= set(started)
        return StartedReplies(started, batches)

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
        result._alone, self._alone = self._alone & leaving, self._alone - leaving
        return result

    def generate(self, last_tokens: Sequence[list[int]]) -> StartedReplies:
        by_uid = dict(zip(self.uids, last_tokens))
        return StartedReplies(
            self.uids,
            [
                _with_processor_lists(lane).generate([by_uid[uid] for uid in lane.uids])
                for lane in self.lanes
            ],
        )

    def filter(self, keep: Sequence[int]) -> None:
        self.uids = [self.uids[index] for index in keep]
        staying = set(self.uids)
        self._alone &= staying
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
    reply_lane_type: type,
    shared_prompt_tokens: int,
    prompt_end: Optional[PromptEnd] = None,
    row_slots: Optional[RowSlots] = None,
    clock: Callable[[], float] = time.monotonic,
    **options: Any,
) -> Any:
    """Create an mlx-lm BatchGenerator that keeps its requests in lanes.

    Prompts longer than ``shared_prompt_tokens`` are read alone, so that each step can
    choose which of them to continue. With a ``prompt_end``, and ``single_pass`` set on
    the generator, replies start in the pass that reads the end of their prompts.
    """

    class LanedBatchGenerator(generate.BatchGenerator):
        def admit(self) -> list[PromptState]:
            """Take in new requests, and describe every prompt still to be read."""
            self._take_in()
            if [entry[UID] for entry in self._currently_processing] != self._prompt_batch.uids:
                # One person's question would be answered to another. Never continue.
                raise RuntimeError("prompts and their requests are out of step")
            now = clock()
            return [
                PromptState(uid, _unread(entry[0]), now - self._arrivals[uid])
                for uid, entry in zip(self._prompt_batch.uids, self._currently_processing)
            ]

        def next_for(self, uids: Iterable[int]) -> tuple[list[Any], list[Any]]:
            """Do one step in which only these prompts are read; the others wait."""
            reading = set(uids)
            rows = [row for row, uid in enumerate(self._prompt_batch.uids) if uid not in reading]
            entries = [self._currently_processing[row] for row in rows]
            held = self._prompt_batch.split(rows) if rows else None
            if held is not None:
                waiting = set(rows)
                self._currently_processing = [
                    entry
                    for row, entry in enumerate(self._currently_processing)
                    if row not in waiting
                ]
            try:
                return self.next()
            finally:
                if held is not None:
                    self._prompt_batch.restore(held)
                    self._currently_processing.extend(entries)
                self._arrivals = {uid: self._arrivals[uid] for uid in self._prompt_batch.uids}

        def _next(self) -> tuple[list[Any], list[Any]]:
            """Do one step: a token for every reply, then a slice of the prompts.

            A reply starts in the step that finishes reading its prompt. mlx-lm starts it
            one step later and hands out its first token in the step after that, behind
            whatever other prompts are read in between.
            """
            replies: list[Any] = []
            if len(self._generation_batch) > 0:
                replies = self._generation_batch.next()
                self._gen_tokens_counter += len(replies)
                self._steps_counter += 1
                if self._steps_counter % POOL_TRIM_STEPS == 0:
                    generate.mx.clear_cache()
            if len(self._generation_batch) >= self.completion_batch_size:
                return [], replies
            self._take_in()
            # Prompts that were kept whole need no reading.
            replies += self._start_read_prompts()
            progress, first = self._read_prompts()
            replies += first + self._start_read_prompts()
            return progress, replies

        def _take_in(self) -> None:
            if self._unprocessed_sequences:
                self._prompt_batch.extend(self._make_batch(len(self._unprocessed_sequences)))

        def _read_prompts(self) -> tuple[list[Any], list[Any]]:
            """Read the next slice of each prompt, as mlx-lm does.

            Returns what was read, and the first tokens of replies that started with it.
            """
            chunks, progress, ending = [], [], set()
            for uid, entry in zip(self._prompt_batch.uids, self._currently_processing):
                parts = entry[0]
                chunk = parts[0][: self.prefill_step_size]
                if chunk:
                    parts[0] = parts[0][len(chunk) :]
                    entry[1] += len(chunk)
                    response = generate.PromptProcessingBatch.Response(
                        uid, (entry[1], entry[2]), False, False
                    )
                    if not parts[0]:
                        parts.pop(0)
                        response.end_of_segment = True
                    progress.append(response)
                    if prompt_end is not None and self.single_pass and _is_read(parts):
                        chunk = chunk + parts[0]
                        ending.add(uid)
                chunks.append(chunk)
            if not progress:
                return progress, []
            self._prompt_tokens_counter += sum(len(chunk) for chunk in chunks)
            began = clock()
            if ending:
                started = self._prompt_batch.read(chunks, ending, prompt_end)
                self._currently_processing = [
                    entry for entry in self._currently_processing if entry[UID] not in ending
                ]
            else:
                self._prompt_batch.prompt(chunks)
            self._prompt_time_counter += clock() - began
            return progress, self._begin(started) if ending else []

        def _start_read_prompts(self) -> list[Any]:
            """Start the replies whose prompts are read up to their last token.

            Returns their first tokens.
            """
            ready = [
                row
                for row, entry in enumerate(self._currently_processing)
                if _is_read(entry[0])
            ]
            if not ready:
                return []
            last = [self._currently_processing[row][0][0] for row in ready]
            leaving = set(ready)
            self._currently_processing = [
                entry
                for row, entry in enumerate(self._currently_processing)
                if row not in leaving
            ]
            return self._begin(self._prompt_batch.split(ready).generate(last))

        def _begin(self, started: StartedReplies) -> list[Any]:
            """Hand out the first tokens of new replies, and put them into lanes."""
            for batch in started.batches:
                # mlx-lm creates its own kind of batch. Ours differs in behavior only.
                batch.__class__ = reply_lane_type
            first = [response for batch in started.batches for response in batch.next()]
            self._gen_tokens_counter += len(first)
            # A reply of one token is over already.
            started.batches = [batch for batch in started.batches if len(batch)]
            self._generation_batch.extend(started)
            return first

        def _make_batch(self, count: int) -> PromptLanes:
            prompts = PromptLanes(prompt_policy)
            taken = [self._unprocessed_sequences.popleft() for _ in range(count)]
            for group, alone in _joint_reads(taken, shared_prompt_tokens):
                self._unprocessed_sequences.extendleft(reversed(group))
                batch = super()._make_batch(len(group))
                # The generator hands over slices that are cut to size, and the size at
                # this moment, which may be zero, says nothing about later ones.
                batch.prefill_step_size = sys.maxsize
                for entry, uid in zip(self._currently_processing[-len(group) :], batch.uids):
                    entry.append(uid)
                    self._arrivals[uid] = clock()
                prompts.extend(PromptLanes(prompt_policy, [batch], alone=alone))
            return prompts

    generator = LanedBatchGenerator(model, **options)
    generator._arrivals = {}
    generator.single_pass = False
    def new_lane() -> Any:
        lane = reply_lane_type.empty(model, generator.sampler)
        return lane if row_slots is None else SlottedLane(lane, row_slots)

    generator._generation_batch = GenerationLanes(reply_policy, new_lane)
    generator._prompt_batch = PromptLanes(prompt_policy)
    return generator


def _unread(parts: Sequence[Sequence[int]]) -> int:
    """Tokens of a prompt before its last one, which starts the reply."""
    return sum(len(part) for part in parts) - 1


def _is_read(parts: Sequence[Sequence[int]]) -> bool:
    return _unread(parts) == 0


def _joint_reads(
    sequences: Sequence[tuple[Any, ...]], shared_prompt_tokens: int
) -> list[tuple[list[Any], bool]]:
    """Group new prompts whose memory can be set up in one go, and say which stay alone.

    mlx-lm describes a new prompt as (id, parts, limit, memory, tokens in memory, ...).
    Short prompts that continue equally long memory need no padding to be merged.
    """
    groups: list[tuple[list[Any], bool]] = []
    shared: dict[int, list[Any]] = {}
    for sequence in sequences:
        if sum(len(part) for part in sequence[1]) > shared_prompt_tokens:
            groups.append(([sequence], True))
            continue
        in_memory = len(sequence[4])
        if in_memory not in shared:
            shared[in_memory] = []
            groups.append((shared[in_memory], False))
        shared[in_memory].append(sequence)
    return groups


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
    tokens = longest * len(batch.tokens)
    return sum(_token_bytes(layer, tokens) for layer in batch.prompt_cache)


def _token_bytes(layer: Any, tokens: int) -> float:
    """Bytes that one token of one reply takes in a layer.

    A layer's own count includes the room it keeps for tokens to come and the rows of
    ended replies, so the blocks it holds are measured by their shape where they have
    one: rows, heads, tokens, size.
    """
    # Empty batch memory fails to describe itself.
    held = [part for part in getattr(layer, "state", ()) if hasattr(part, "nbytes")]
    blocks = [part for part in held if getattr(part, "ndim", 0) == 4 and part.size]
    if blocks:
        return sum(part.nbytes / (part.shape[0] * part.shape[2]) for part in blocks)
    return (sum(part.nbytes for part in held) if held else layer.nbytes) / tokens
