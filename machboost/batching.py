"""Continuous batching for resident text models.

One worker thread owns the model. Requests join and leave a shared decode batch
between steps, so concurrent chats progress together instead of queueing behind
one another. Work that cannot be batched runs on the same thread between steps.
"""

from __future__ import annotations

from collections import deque
import copy
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
import math
import os
import queue
import sys
import threading
import time
from typing import Any, Callable, Iterable, NamedTuple, Optional, Protocol, Sequence

from machboost.accelerator import Accelerator, DraftSettings
from machboost.batched_pictures import PicturePrompt
from machboost.detokenizers import new_detokenizer
from machboost.drafting import (
    DraftModel,
    GuessPlanner,
    SoloDrafting,
    measure_round_seconds,
)
from machboost.guided import ReplyGuide, guide_for
from machboost.lanes import PaddingBudget, PromptState, RowSlots, laned_generator
from machboost.prompt_end import single_pass_end
from machboost.row_slots import MLXRowSlots


DEFAULT_MAX_BATCH = 32
MAX_BATCH_LIMIT = 64
MAX_BATCH_ENV = "MACHBOOST_MAX_BATCH"
MEMORY_FRACTION_ENV = "MACHBOOST_BATCH_MEMORY_FRACTION"
DEFAULT_MEMORY_FRACTION = 0.85
CANCEL_POLL_SECONDS = 0.1
# With nothing running, how long the engine waits for requests that are being prepared, so
# that those which arrive together are read together.
GATHER_SECONDS = 0.02
# How long a request counts as on its way after it reached the server. One that takes
# longer to prepare must not hold others back.
ARRIVAL_WINDOW_SECONDS = 0.05
# How long the engine keeps its unused buffers once it has nothing to do. Getting new ones
# makes the next request slower.
POOL_KEEP_SECONDS = 30.0
PREFILL_SLICE_ENV = "MACHBOOST_PREFILL_SLICE_SECONDS"
DEFAULT_PREFILL_SLICE_SECONDS = 0.25
# How often a reply is resumed after the GPU gave up on a batch. Other programs can take
# the memory it needs, and that passes.
MAX_RESUMES = 4
GPU_FAILURES = ("[METAL] Command buffer execution failed", "[metal::malloc]")
RESUME_PAUSE_SECONDS = 0.25
# Finished conversations kept so that their next turn starts at once: how many, and the
# share of the GPU's memory they may take.
PROMPT_CACHE_ENTRIES = 32
PROMPT_CACHE_SHARE = 1 / 8
PROMPT_CACHE_MIN_BYTES = 2 * 1024 * 1024 * 1024
# Longer prompts are read one at a time.
SHARED_PROMPT_TOKENS = 512
# Padding that replies may share before they are split into lanes, as a share of the
# model's weights. A second lane reads the weights again for each token, so padding is
# the cheaper choice up to a point. The limit in bytes protects memory with large models.
LANE_PADDING_SHARE = 0.5
LANE_PADDING_BYTES = 1024 * 1024 * 1024
# Reading prompts side by side gains little, so padding is hardly worth it there.
PROMPT_LANE_PADDING_BYTES = 128 * 1024 * 1024
# Rotating and recurrent caches cannot rewind, so a reusable checkpoint is kept
# before the final role header, which chat templates may rewrite on a follow-up.
CHECKPOINT_TAIL_TOKENS = 64
CHECKPOINT_MIN_TOKENS = 256
# Questions of different lengths, so rows need different padding. Measured drift
# stays below 0.15 on supported models; wrong positions or masks exceed 0.5.
SELF_CHECK_QUESTIONS = (
    "Hi",
    "What is the capital of France? Answer with one word.",
    "Count from one to ten in words, separated by commas, and write nothing else "
    "before or after the list.",
)
SELF_CHECK_TOKENS = 4
SELF_CHECK_MAX_DRIFT = 0.4
SPEED_CHECK_QUESTION = "Write a Python function that reverses a string, with a docstring."
SPEED_CHECK_TOKENS = 512


class PromptTurn(NamedTuple):
    """The prompts to read in one step, and how many tokens of each."""

    uids: list[int]
    tokens: int


class PrefillPacer:
    """Decide what to read next, so that prompts neither freeze replies nor each other.

    A step reads as much as fits a time budget at the measured speed, and streaming
    replies are owed decode time in proportion. Reading long prompts side by side is no
    faster than one after the other, it only makes all of them late. So the one with the
    least left to read goes first, and waiting counts in a prompt's favor, so that short
    ones cannot hold up a long one forever. Very short prompts are read together, and
    after a few such turns a long prompt gets one.
    """

    MAX_TOKENS = 2048
    MIN_TOKENS = 64
    # Smaller readings say more about fixed costs than about reading speed.
    MIN_SAMPLE = 256
    # A prompt is short if this many of them fit into one step.
    SHORT_FACTOR = 4
    # Reading time that each second of waiting makes up for.
    WAITING_CREDIT = 0.5
    # Turns that short prompts may take in a row while a long one waits.
    SHORT_TURNS = 3
    # Decode time that streams lend to prompts which can be answered quickly.
    QUICK_START_SECONDS = 0.25

    def __init__(
        self,
        *,
        busy_seconds: Optional[float] = None,
        idle_seconds: float = 1.0,
        decode_share: float = 1 / 3,
    ) -> None:
        self.busy_seconds = (
            float(os.environ.get(PREFILL_SLICE_ENV, DEFAULT_PREFILL_SLICE_SECONDS))
            if busy_seconds is None
            else busy_seconds
        )
        self.idle_seconds = idle_seconds
        self.decode_share = decode_share
        self._rate: Optional[float] = None
        self._owed = 0.0
        self._short_turns = 0

    def step_tokens(self, *, streaming: bool) -> int:
        if self._rate is None:
            return self.MAX_TOKENS // 4 if streaming else self.MAX_TOKENS
        budget = self.busy_seconds if streaming else self.idle_seconds
        tokens = int(self._rate * budget) // self.MIN_TOKENS * self.MIN_TOKENS
        return max(self.MIN_TOKENS, min(self.MAX_TOKENS, tokens))

    def next_turn(self, prompts: Sequence[PromptState], *, streaming: bool) -> PromptTurn:
        size = self.step_tokens(streaming=streaming)
        ready = [prompt.uid for prompt in prompts if not prompt.unread]
        unread = [prompt for prompt in prompts if prompt.unread]
        short = sorted(
            (prompt for prompt in unread if self._is_short(prompt, size)),
            key=lambda prompt: prompt.unread,
        )
        long_waits = len(short) < len(unread)
        if short and not (long_waits and self._short_turns >= self.SHORT_TURNS):
            self._short_turns += 1
            # They are padded to the longest, so that is what each of them costs.
            together = [
                prompt
                for count, prompt in enumerate(short, 1)
                if count == 1 or count * prompt.unread <= size
            ]
            return PromptTurn(
                ready + [prompt.uid for prompt in together], together[-1].unread
            )
        if ready or not unread:
            # Answers that can start do so before the next long read.
            return PromptTurn(ready, 0)
        self._short_turns = 0
        credit = (self._rate or 0.0) * self.WAITING_CREDIT
        long = [prompt for prompt in unread if not self._is_short(prompt, size)]
        first = min(long, key=lambda prompt: prompt.unread - prompt.waited_seconds * credit)
        return PromptTurn([first.uid], size)

    def decode_only(self, prompts: Sequence[PromptState]) -> bool:
        """Whether replies are still owed time. Quick starts can borrow a little of it."""
        if self._owed <= 0:
            return False
        if self._owed > self.QUICK_START_SECONDS:
            return True
        size = self.step_tokens(streaming=True)
        return not any(self._is_short(prompt, size) for prompt in prompts)

    def _is_short(self, prompt: PromptState, size: int) -> bool:
        return prompt.unread <= max(self.MIN_TOKENS, size // self.SHORT_FACTOR)

    def record_prefill(self, tokens: int, seconds: float) -> None:
        if tokens >= self.MIN_SAMPLE and seconds > 0:
            rate = tokens / seconds
            self._rate = rate if self._rate is None else 0.7 * self._rate + 0.3 * rate
        self._owed += seconds * self.decode_share / (1.0 - self.decode_share)

    def record_decode(self, seconds: float) -> None:
        self._owed = max(0.0, self._owed - seconds)


class ArrivalBoard(Protocol):
    """Knows which request threads are about to hand a request to an engine."""

    def announce(self) -> None:
        """Say that this thread has received a request."""

    def withdraw(self) -> None:
        """Say that this thread has handed its request in, or will not."""

    def expected(self) -> bool:
        """Whether any request is on its way."""


class RecentArrivals:
    """Count a thread as on its way for a short time after it announced itself."""

    def __init__(
        self,
        window_seconds: float = ARRIVAL_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._window = window_seconds
        self._clock = clock
        self._since: dict[int, float] = {}
        self._lock = threading.Lock()

    def announce(self) -> None:
        with self._lock:
            self._since[threading.get_ident()] = self._clock()

    def withdraw(self) -> None:
        with self._lock:
            self._since.pop(threading.get_ident(), None)

    def expected(self) -> bool:
        with self._lock:
            earliest = self._clock() - self._window
            return any(since >= earliest for since in self._since.values())


# Shared by the server's request threads and every engine in the process.
ARRIVALS: ArrivalBoard = RecentArrivals()


class BatchCancelled(RuntimeError):
    """The request was cancelled before it completed."""


def default_max_batch() -> int:
    return validate_max_batch(os.environ.get(MAX_BATCH_ENV, DEFAULT_MAX_BATCH))


def validate_max_batch(value: Any) -> int:
    batch = int(value)
    if not 1 <= batch <= MAX_BATCH_LIMIT:
        raise ValueError(f"max batch must be between 1 and {MAX_BATCH_LIMIT}")
    return batch


@dataclass(frozen=True)
class PromptCacheSettings:
    enabled: bool = False
    max_size: int = 8
    max_bytes: int = 2 * 1024 * 1024 * 1024
    namespace: str = "default"
    # How much of the end will differ next time, for caches that cannot be cut back.
    tail_tokens: int = CHECKPOINT_TAIL_TOKENS


@dataclass(frozen=True)
class ThinkingBudget:
    """Close a reasoning block that is still open after this many tokens."""

    limit: int
    end_token: int
    # For models that choose whether to think: the token with which they start.
    start_token: Optional[int] = None


@dataclass(frozen=True)
class BatchRequest:
    prompt: tuple[int, ...]
    max_tokens: int
    stop_tokens: tuple[int, ...] = ()
    generation_options: dict[str, Any] = field(default_factory=dict)
    prompt_cache: PromptCacheSettings = PromptCacheSettings()
    thinking_budget: Optional[ThinkingBudget] = None
    # Keeps this reply within a format. It follows the reply, so it serves only one.
    guide: Optional[ReplyGuide] = None
    # What an earlier batch wrote of this reply before it failed.
    written: tuple[int, ...] = ()
    # For a prompt with pictures, whose tokens do not say what is in them.
    picture: Optional[PicturePrompt] = None


@dataclass(frozen=True)
class BatchToken:
    token: int
    finish_reason: Optional[str] = None
    cached_prompt_tokens: int = 0
    guessed: bool = False


class BatchBackend(Protocol):
    """The model-specific half of the engine. Called only on the worker thread."""

    def insert(self, request: BatchRequest) -> int: ...

    def step(self) -> list[tuple[int, BatchToken]]: ...

    def remove(self, uids: Sequence[int]) -> None: ...

    def has_room(self) -> bool: ...

    def reset(self) -> None: ...

    def recoverable(self, error: Exception) -> bool:
        """Whether the same requests may well succeed in a new batch."""

    def idle(self) -> None: ...

    def trim(self) -> None: ...

    def close(self) -> None: ...


class _Submission:
    def __init__(self, request: BatchRequest) -> None:
        self.request = request
        self.events: queue.SimpleQueue[BatchToken | BaseException] = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.written: list[int] = []
        self.resumes = 0


class BatchEngine:
    """Run a backend's decode loop on a dedicated thread."""

    def __init__(
        self,
        *,
        max_batch: int,
        name: str = "machboost-batch",
        arrivals: ArrivalBoard = ARRIVALS,
        gather_seconds: float = GATHER_SECONDS,
    ) -> None:
        self.max_batch = validate_max_batch(max_batch)
        self._arrivals = arrivals
        self._gather_seconds = gather_seconds
        self.backend: Optional[BatchBackend] = None
        self.disabled_reason: Optional[str] = None
        self._inbox: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._waiting: deque[_Submission] = deque()
        self._active: dict[int, _Submission] = {}
        # Replies at once. Less than max_batch for a while after the GPU gave up.
        self._limit = self.max_batch
        self._closed = False
        # Why the engine can no longer serve anyone, if that ever happens.
        self._broken: Optional[Exception] = None
        self._worked = False
        self._lock = threading.Lock()
        self._steps = 0
        self._decoded = 0
        self._peak = 0
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run a function on the model thread, between decode steps."""
        if threading.current_thread() is self._thread:
            return function(*args, **kwargs)
        return self.submit(function, *args, **kwargs).result()

    def submit(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        future: Future[Any] = Future()
        self._post((future, function, args, kwargs))
        return future

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        """Match the executor interface used by single-request adapters."""
        self.close()

    def enable(self, factory: Callable[..., BatchBackend], *args: Any, **kwargs: Any) -> bool:
        """Attach a backend, or stay at one request when the model cannot batch."""
        try:
            self.backend = self.call(factory, *args, max_batch=self.max_batch, **kwargs)
            return True
        except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
            self.max_batch = 1
            self.disabled_reason = str(exc)
            # Everything still works, but only one request at a time, so do not hide it.
            print(f"Requests to this model will not share it: {exc}", file=sys.stderr)
            return False

    def stream(
        self,
        request: BatchRequest,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterable[BatchToken]:
        submission = _Submission(request)
        self._post(submission)
        self._arrivals.withdraw()
        finished = False
        try:
            while True:
                try:
                    event = submission.events.get(
                        timeout=None if cancel_event is None else CANCEL_POLL_SECONDS
                    )
                except queue.Empty:
                    if cancel_event is not None and cancel_event.is_set():
                        raise BatchCancelled("request cancelled") from None
                    continue
                if isinstance(event, BaseException):
                    finished = True
                    raise event
                finished = event.finish_reason is not None
                yield event
                if finished:
                    return
        finally:
            if not finished:
                submission.cancelled.set()

    def snapshot(self) -> dict[str, Any]:
        drafting = getattr(self.backend, "drafting_info", None)
        return {
            "enabled": self.backend is not None,
            "disabled_reason": self.disabled_reason,
            "max_batch": self.max_batch,
            "active": len(self._active),
            "waiting": len(self._waiting),
            "peak_batch": self._peak,
            "decode_steps": self._steps,
            "decoded_tokens": self._decoded,
            "drafting": drafting() if callable(drafting) else None,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._inbox.put(None)
        self._thread.join()

    def _post(self, item: Any) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("accelerator worker is closed")
            self._inbox.put(item)

    def _loop(self) -> None:
        while True:
            if self._worked and not (self._active or self._waiting):
                self._worked = False
                self._limit = self.max_batch
                self._guard(lambda backend: backend.idle())
                if not self._rest():
                    break
            busy = bool(self._active or self._waiting)
            if not self._drain(block=not busy) or not self._gather():
                break
            self._drop_cancelled()
            self._admit()
            if self._active:
                self._step()
            if self._broken is not None:
                break
        error = self._broken or RuntimeError("accelerator worker is closed")
        self._close_inbox(error)
        self._fail_all(error)
        if self.backend is not None:
            self.backend.close()
            self.backend = None

    def _drain(self, *, block: bool) -> bool:
        while True:
            try:
                item = self._inbox.get(block=block)
            except queue.Empty:
                return True
            block = False
            if not self._take(item):
                return False
            if self._active and not isinstance(item, _Submission):
                return True  # Running replies get a step before the next piece of work.

    def _take(self, item: Any) -> bool:
        """Accept one item from the inbox. False means the engine was closed."""
        if item is None:
            return False
        if isinstance(item, _Submission):
            self._waiting.append(item)
            return True
        future, function, args, kwargs = item
        try:
            future.set_result(function(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return True

    def _rest(self) -> bool:
        """With nothing to do, wait for work, and give buffers back if none comes."""
        try:
            item = self._inbox.get(timeout=POOL_KEEP_SECONDS)
        except queue.Empty:
            self._guard(lambda backend: backend.trim())
            return True
        return self._take(item)

    def _gather(self) -> bool:
        """With no reply running, wait a moment for requests that are on their way.

        Reading their prompts in one go starts all of them sooner than reading the
        first one alone while the others queue behind it.
        """
        if self._active:
            return True
        deadline = time.monotonic() + self._gather_seconds
        while self._waiting and self._arrivals.expected():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = self._inbox.get(timeout=remaining)
            except queue.Empty:
                break
            if not self._take(item):
                return False
        # Whatever was handed in while this thread was waking up is here already.
        return self._drain(block=False)

    def _drop_cancelled(self) -> None:
        if any(item.cancelled.is_set() for item in self._waiting):
            self._waiting = deque(
                item for item in self._waiting if not item.cancelled.is_set()
            )
        cancelled = [uid for uid, item in self._active.items() if item.cancelled.is_set()]
        if cancelled:
            for uid in cancelled:
                del self._active[uid]
            self._guard(lambda backend: backend.remove(cancelled))

    def _admit(self) -> None:
        while self._waiting and len(self._active) < self._limit:
            # Always admit one request; otherwise wait for memory to free up.
            if self._active and not self.backend.has_room():
                return
            submission = self._waiting.popleft()
            try:
                uid = self.backend.insert(submission.request)
            except Exception as exc:
                submission.events.put(exc)
                continue
            self._active[uid] = submission
            self._peak = max(self._peak, len(self._active))
            if submission.request.picture is not None and len(self._active) > 1:
                return  # Reading it took a while, so the others go on before the next one.

    def _step(self) -> None:
        self._worked = True
        results = self._guard(lambda backend: backend.step()) or ()
        self._steps += 1
        for uid, token in results:
            submission = self._active.get(uid)
            if submission is None:
                continue
            self._decoded += 1
            submission.written.append(token.token)
            if token.finish_reason is not None:
                del self._active[uid]
            submission.events.put(token)

    def _guard(self, action: Callable[[BatchBackend], Any]) -> Any:
        try:
            return action(self.backend)
        except Exception as exc:
            # A failed step leaves the shared batch in an unknown state.
            active, self._active = list(self._active.values()), {}
            try:
                resumes = self.backend.recoverable(exc)
                self.backend.reset()
                if resumes:
                    self._resume(active, exc)
                else:
                    self._refuse(active, exc)
            except Exception as failure:
                # Without a batch nothing can be served. Say so to everyone, rather than
                # leave them waiting for a thread that is gone.
                self._refuse(active, exc)
                self._broken = failure
            return None

    @staticmethod
    def _refuse(submissions: Iterable[_Submission], error: Exception) -> None:
        for submission in submissions:
            submission.events.put(error)

    def _resume(self, submissions: Sequence[_Submission], error: Exception) -> None:
        """Let replies go on where they stopped, in a batch half as large."""
        lost = [item for item in submissions if item.resumes >= MAX_RESUMES]
        self._refuse(lost, error)
        going_on = [item for item in submissions if item.resumes < MAX_RESUMES]
        for item in going_on:
            item.resumes += 1
            item.request = replace(item.request, written=tuple(item.written))
        self._waiting.extendleft(reversed(going_on))
        self._limit = max(1, len(submissions) // 2)
        if going_on:
            time.sleep(RESUME_PAUSE_SECONDS * max(item.resumes for item in going_on))

    def _close_inbox(self, error: BaseException) -> None:
        """Refuse new work, and answer what arrived before the refusal."""
        with self._lock:
            self._closed = True
        while True:
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, _Submission):
                item.events.put(error)
            elif item is not None:
                item[0].set_exception(error)

    def _fail_all(self, error: BaseException) -> None:
        for submission in (*self._active.values(), *self._waiting):
            submission.events.put(error)
        self._active.clear()
        self._waiting.clear()


class MLXBatchBackend:
    """Batch text generation through mlx-lm's BatchGenerator."""

    def __init__(self, service: Any, *, max_batch: int) -> None:
        import mlx.core as mx
        from mlx_lm import generate as _  # noqa: F401 - verifies the runtime
        import importlib

        self._mx = mx
        self._generate = importlib.import_module("mlx_lm.generate")
        self._cache_module = importlib.import_module("mlx_lm.models.cache")
        self._sampling = importlib.import_module("mlx_lm.sample_utils")
        self.service = service
        self.max_batch = max_batch
        self._stream = mx.new_thread_local_stream(mx.default_device())
        self._prompt_caches: Any = None
        self._requests: dict[int, tuple[BatchRequest, int]] = {}
        self._pacer = PrefillPacer()
        self._reported: set[int] = set()
        self._checkpoints: set[int] = set()
        self._finished: list[tuple[BatchRequest, Sequence[int], Any]] = []
        fraction = float(os.environ.get(MEMORY_FRACTION_ENV, DEFAULT_MEMORY_FRACTION))
        limit = mx.device_info().get("max_recommended_working_set_size", 0)
        self._memory_limit = int(limit * fraction)
        self._cache_bytes = max(PROMPT_CACHE_MIN_BYTES, int(limit * PROMPT_CACHE_SHARE))
        self._vocabulary: Optional[int] = None
        self._reply_policy = PaddingBudget(self._reply_padding(service.model))
        self._prompt_policy = PaddingBudget(PROMPT_LANE_PADDING_BYTES)
        probe = self._cache_module.make_prompt_cache(service.model)
        for layer in probe:
            if not hasattr(layer, "merge"):
                raise ValueError(f"{type(layer).__name__} does not support batching")
        # An empty sliding-window cache looks trimmable but stops being so once full.
        self._trimmable = self._cache_module.can_trim_prompt_cache(probe) and not any(
            getattr(layer, "max_size", 0) for layer in probe
        )
        self._drafting: Optional[SoloDrafting] = None
        # Why guessing is off: words for people, and the error behind them.
        self._drafting_off: Optional[tuple[str, Optional[str]]] = None
        # Whether replies start in the pass that reads the end of their prompts.
        self._single_pass = False
        self._row_slots: RowSlots = MLXRowSlots(self._generate)
        self._batch = self._new_batch()
        self._self_check()
        self._check_single_pass()

    @staticmethod
    def _reply_padding(model: Any) -> int:
        """Bytes of padding that cost less than reading the weights once more."""
        from mlx.utils import tree_flatten

        if not hasattr(model, "parameters"):
            return LANE_PADDING_BYTES
        weights = sum(array.nbytes for _, array in tree_flatten(model.parameters()))
        return min(int(weights * LANE_PADDING_SHARE), LANE_PADDING_BYTES)

    def _self_check(self) -> None:
        """Refuse to batch when rows of different lengths change the output."""
        prompts = [self._check_prompt(text) for text in SELF_CHECK_QUESTIONS]
        alone = [self._run_check([prompt])[0] for prompt in prompts]
        for expected, actual in zip(alone, self._run_check(prompts)):
            for (token, probabilities), (other, others) in zip(expected, actual):
                drift = float(self._mx.abs(probabilities - others).sum()) / 2
                if not drift <= SELF_CHECK_MAX_DRIFT:
                    raise ValueError("batched output differs from single-request output")
                if token != other:
                    break

    def _check_single_pass(self) -> None:
        """Start replies with their prompts' last pass, if that gives the same replies."""
        prompts = [self._check_prompt(text) for text in SELF_CHECK_QUESTIONS]
        try:
            expected = self._run_check(prompts)
            self._batch.single_pass = True
            actual = self._run_check(prompts)
            for one, other in zip(expected, actual):
                for (token, probabilities), (same, others) in zip(one, other, strict=True):
                    drift = float(self._mx.abs(probabilities - others).sum()) / 2
                    if token != same or not drift <= SELF_CHECK_MAX_DRIFT:
                        raise ValueError("the first token differs")
        except Exception:
            # Only a shortcut: the model keeps starting replies the usual way.
            self.reset()
            return
        self._single_pass = True

    def enable_drafting(self, load: Callable[[], DraftModel]) -> bool:
        """Guess tokens for single requests, if that is measurably faster here."""
        try:
            model = load()
            planner = GuessPlanner(self._measure_drafting(model))
        except Exception as exc:
            # Guessing is optional, so nothing about it may stop the model.
            self._drafting_off = ("it could not be loaded", str(exc) or type(exc).__name__)
            self.reset()
            return False
        if not planner.count():
            self._drafting_off = ("no speed gain measured on this Mac", None)
            return False
        self._drafting = SoloDrafting(model, planner)
        return True

    def drafting_info(self) -> Optional[dict[str, Any]]:
        if self._drafting is not None:
            return {"active": True, "reason": None, **self._drafting.snapshot()}
        if self._drafting_off is not None:
            reason, error = self._drafting_off
            return {"active": False, "reason": reason, "error": error}
        return None

    def _measure_drafting(self, model: DraftModel) -> list[float]:
        prompt = self._check_prompt(SPEED_CHECK_QUESTION)
        uid = self.insert(BatchRequest(prompt, SPEED_CHECK_TOKENS))
        try:
            while not self._batch.next()[1]:
                pass
            with self._mx.stream(self._stream):
                return measure_round_seconds(
                    model, self._batch._generation_batch.only(), self._batch.next
                )
        finally:
            self.remove([uid])

    def _check_prompt(self, text: str) -> tuple[int, ...]:
        tokenizer = self.service.tokenizer
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except (AttributeError, TypeError, ValueError):
            pass
        return tuple(tokenizer.encode(text))

    def _run_check(self, prompts: Sequence[tuple[int, ...]]) -> list[list[tuple[int, Any]]]:
        mx = self._mx
        outputs = {
            self.insert(BatchRequest(prompt, SELF_CHECK_TOKENS)): [] for prompt in prompts
        }
        remaining = len(outputs)
        while remaining:
            for response in self._batch.next()[1]:
                outputs[response.uid].append(
                    (int(response.token), mx.exp(response.logprobs.astype(mx.float32)))
                )
                if response.finish_reason is not None:
                    self._forget(response.uid)
                    remaining -= 1
        return list(outputs.values())

    def _new_batch(self) -> Any:
        model = self.service.model
        lane = _aligned_generation_batch(self._generate)
        batch = laned_generator(
            self._generate,
            model,
            reply_policy=self._reply_policy,
            prompt_policy=self._prompt_policy,
            reply_lane_type=lane,
            prompt_end=single_pass_end(self._generate, model),
            row_slots=self._row_slots,
            completion_batch_size=self.max_batch,
            prefill_batch_size=self.max_batch,
            shared_prompt_tokens=SHARED_PROMPT_TOKENS,
            stream=self._stream,
        )
        batch.single_pass = self._single_pass
        return batch

    def insert(self, request: BatchRequest) -> int:
        # A next turn that is already here must find the previous one.
        self._file_finished()
        if self._drafting is not None:
            with self._mx.stream(self._stream):
                self._drafting.rejoin()
        prompt = [*request.prompt, *request.written]
        if request.guide is not None:
            request.guide.restart(request.written)
        cache, rest = None, prompt
        store = self._store(request.prompt_cache)
        if store is not None:
            cache, rest = store.fetch_nearest_cache(self._key(request), prompt)
            if cache is not None and not rest:
                # At least one token must be evaluated to produce logits.
                if self._cache_module.can_trim_prompt_cache(cache):
                    self._cache_module.trim_prompt_cache(cache, 1)
                    rest = prompt[-1:]
                else:
                    cache, rest = None, prompt
        cached = len(prompt) - len(rest)
        if request.picture is not None and cached < request.picture.text_start:
            cached = 0
            cache, rest = self._read_pictures(request, prompt)
        segments = [rest]
        tail = request.prompt_cache.tail_tokens
        if (
            store is not None
            and not self._trimmable
            and len(rest) > max(CHECKPOINT_MIN_TOKENS, tail)
        ):
            segments = [rest[:-tail], rest[-tail:]]
        checkpointed = len(segments) > 1
        sampler, processors = self._sampler(request, len(request.prompt))
        machine = self._generate.SequenceStateMachine(
            {"normal": [((token,), None) for token in request.stop_tokens]}
            if request.stop_tokens
            else {},
            initial="normal",
        )
        (uid,) = self._batch.insert_segments(
            segments=[segments],
            max_tokens=[request.max_tokens - len(request.written)],
            caches=[cache],
            all_tokens=[prompt[: len(prompt) - len(rest)]],
            samplers=[sampler],
            logits_processors=[processors],
            state_machines=[machine],
        )
        self._requests[uid] = (request, cached)
        if checkpointed:
            self._checkpoints.add(uid)
        return uid

    def _read_pictures(self, request: BatchRequest, prompt: list[int]) -> tuple[Any, list[int]]:
        """Read the start of a prompt with its pictures. Replies pause meanwhile."""
        count = request.picture.split(request.prompt_cache.tail_tokens)
        with self._mx.stream(self._stream):
            cache = request.picture.read(count)
            # The batch goes on in this memory, so a next turn needs its own.
            self._keep(request, prompt[:count], copy.deepcopy(cache))
        return cache, prompt[count:]

    def step(self) -> list[tuple[int, BatchToken]]:
        self._file_finished()
        drafted = self._drafted_step()
        if drafted is not None:
            return drafted
        prompt_responses, responses = self._paced_next()
        # Only prompts that were split for it, and only at the split.
        checkpoints = [
            response.uid
            for response in prompt_responses
            if response.end_of_segment and response.uid in self._checkpoints
        ]
        if checkpoints:
            self._checkpoints.difference_update(checkpoints)
            for uid, (cache, tokens) in self._batch.extract_cache(checkpoints).items():
                self._remember(uid, tokens, cache)
        results = []
        for response in responses:
            uid = response.uid
            cached = 0
            if uid not in self._reported:
                self._reported.add(uid)
                cached = self._requests[uid][1]
            results.append(
                (uid, BatchToken(int(response.token), response.finish_reason, cached))
            )
            if response.finish_reason is not None:
                self._finished.append(
                    (self._requests[uid][0], response.all_tokens, response.prompt_cache)
                )
                self._forget(uid)
        return results

    def _file_finished(self) -> None:
        """Keep finished conversations, once their last words are on the way."""
        finished, self._finished = self._finished, []
        kept = [entry for entry in finished if self._store(entry[0].prompt_cache) is not None]
        if not kept:
            return
        with self._mx.stream(self._stream):
            caches = FinishedRow.extract_all([row for _, _, row in kept])
            # One wait for all of them. Left lazy, each would keep its whole batch in memory.
            self._mx.eval([layer.state for cache in caches for layer in cache])
        for (request, tokens, _), cache in zip(kept, caches):
            self._store(request.prompt_cache).insert_cache(self._key(request), list(tokens), cache)

    def _drafted_step(self) -> Optional[list[tuple[int, BatchToken]]]:
        # Only a reply that is already streaming, with nobody else to serve.
        if self._drafting is None or len(self._requests) != 1 or not self._reported:
            return None
        ((uid, (request, _)),) = self._requests.items()
        if request.guide is not None:
            return None  # It cannot take back what it read of a wrong guess.
        try:
            with self._mx.stream(self._stream):
                result = self._drafting.step(self._batch._generation_batch.only(), request)
        except Exception as exc:
            # This reply is lost, but later ones must not fail the same way.
            self._drafting = None
            self._drafting_off = ("it failed during a reply", str(exc) or type(exc).__name__)
            raise
        if result is None:
            return None
        if result.finish_reason is not None:
            self._remember(uid, result.context, result.caches)
            self._batch.remove([uid])
            self._forget(uid)
        last = len(result.tokens) - 1
        return [
            (
                uid,
                BatchToken(
                    token,
                    result.finish_reason if index == last else None,
                    guessed=0 < index <= result.accepted,
                ),
            )
            for index, token in enumerate(result.tokens)
        ]

    def _paced_next(self) -> tuple[list[Any], list[Any]]:
        batch, pacer = self._batch, self._pacer
        # Requests that have produced a token are streaming; the rest are prompts.
        streaming = len(self._reported) > 0
        batch.completion_batch_size = self.max_batch
        prompts = batch.admit()
        if streaming and prompts and pacer.decode_only(prompts):
            # A full batch makes the generator decode without touching prompts.
            batch.completion_batch_size = 0
            turn = PromptTurn([prompt.uid for prompt in prompts], 0)
        else:
            turn = pacer.next_turn(prompts, streaming=streaming)
        batch.prefill_step_size = turn.tokens
        evaluated = batch._prompt_tokens_counter
        prefill_seconds = batch._prompt_time_counter
        started = time.perf_counter()
        result = batch.next_for(turn.uids)
        elapsed = time.perf_counter() - started
        prefill_seconds = batch._prompt_time_counter - prefill_seconds
        evaluated = batch._prompt_tokens_counter - evaluated
        if evaluated > 0:
            pacer.record_prefill(evaluated, prefill_seconds)
        # Every step decodes one token for each reply before it reads.
        pacer.record_decode(elapsed - prefill_seconds)
        return result

    def remove(self, uids: Sequence[int]) -> None:
        if self._drafting is not None:
            self._drafting.drop()
        self._batch.remove(list(uids))
        for uid in uids:
            self._forget(uid)

    def has_room(self) -> bool:
        if self._fits():
            return True
        # Kept prompts only save time, so they go before a request has to wait.
        if self._prompt_caches is not None and len(self._prompt_caches):
            self._prompt_caches.trim_to(n_sequences=0, n_bytes=0)
            self._mx.clear_cache()
        return self._fits()

    def _fits(self) -> bool:
        return not self._memory_limit or self._mx.get_active_memory() < self._memory_limit

    def reset(self) -> None:
        if self._drafting is not None:
            self._drafting.drop()
        self._batch.close()
        self._requests.clear()
        self._reported.clear()
        self._checkpoints.clear()
        self._finished.clear()
        self._batch = self._new_batch()

    def recoverable(self, error: Exception) -> bool:
        if not any(text in str(error) for text in GPU_FAILURES):
            return False
        # Kept prompts only save time, and the memory may be what was missing.
        if self._prompt_caches is not None:
            self._prompt_caches.trim_to(n_sequences=0, n_bytes=0)
        self._mx.clear_cache()
        return True

    def idle(self) -> None:
        self._file_finished()

    def trim(self) -> None:
        """Return buffers freed by finished requests to the system."""
        self._mx.clear_cache()

    def close(self) -> None:
        self._batch.close()
        self._requests.clear()
        self._prompt_caches = None

    def _forget(self, uid: int) -> None:
        self._checkpoints.discard(uid)
        self._requests.pop(uid, None)
        self._reported.discard(uid)

    def _key(self, request: BatchRequest) -> tuple[Any, ...]:
        return (id(self.service.model), request.prompt_cache.namespace)

    def _store(self, settings: PromptCacheSettings) -> Any:
        if not settings.enabled or settings.max_size <= 0 or settings.max_bytes <= 0:
            return None
        # Everyone shares the store, so its size is the engine's and not a request's.
        if self._prompt_caches is None:
            self._prompt_caches = self._cache_module.LRUPromptCache(
                max_size=PROMPT_CACHE_ENTRIES, max_bytes=self._cache_bytes
            )
        return self._prompt_caches

    def _remember(self, uid: int, tokens: Sequence[int], cache: Any) -> None:
        self._keep(self._requests[uid][0], tokens, cache)

    def _keep(self, request: BatchRequest, tokens: Sequence[int], cache: Any) -> None:
        store = self._store(request.prompt_cache)
        if store is not None and cache is not None:
            # A lazy extract would keep the whole batch it came from in memory.
            self._mx.eval([layer.state for layer in cache])
            store.insert_cache(self._key(request), list(tokens), cache)

    def _sampler(self, request: BatchRequest, prompt_length: int) -> tuple[Any, list[Any]]:
        options = request.generation_options
        sampler = self._sampling.make_sampler(**self._sampler_options(options))
        window = int(options.get("repeat_last_n", 64))
        if window < 0:
            window = prompt_length + request.max_tokens
        processors = self._sampling.make_logits_processors(
            repetition_penalty=_float(options.get("repeat_penalty")),
            repetition_context_size=window,
            presence_penalty=_float(options.get("presence_penalty")),
            presence_context_size=window,
            frequency_penalty=_float(options.get("frequency_penalty")),
            frequency_context_size=window,
        )
        if request.thinking_budget is not None:
            processors = [*processors, self._budget_processor(request, prompt_length)]
        if request.guide is not None:
            processors = [*processors, request.guide]
        return sampler, processors

    def _sampler_options(self, options: dict[str, Any]) -> dict[str, Any]:
        """Check the values here: a sampler that raises would end every reply in the batch."""
        checked = {
            name: float(options.get(option) or 0.0)
            for name, option in (("temp", "temperature"), ("top_p", "top_p"), ("min_p", "min_p"))
        }
        for name, value in checked.items():
            if not math.isfinite(value) or value < 0 or (name != "temp" and value > 1):
                raise ValueError(f"{name} is out of range: {value}")
        top_k = int(options.get("top_k") or 0)
        # Keeping the best of more tokens than exist keeps them all.
        checked["top_k"] = top_k if top_k > 0 and top_k < self._vocabulary_size() else 0
        return checked

    def _vocabulary_size(self) -> int:
        """Tokens the model scores, or 0 when it does not say."""
        if self._vocabulary is None:
            self._vocabulary = self._find_vocabulary_size()
        return self._vocabulary

    def _find_vocabulary_size(self) -> int:
        arguments = getattr(self.service.model, "args", None)
        for source in (arguments, getattr(arguments, "text_config", None)):
            size = source.get("vocab_size") if isinstance(source, dict) else getattr(source, "vocab_size", None)
            if size:
                return int(size)
        return len(getattr(self.service.tokenizer, "vocab", ()) or ())

    def _budget_processor(self, request: BatchRequest, prompt_length: int) -> Any:
        # Stays lazy: reading tokens back would stall every row in the batch.
        mx, budget = self._mx, request.thinking_budget

        def force_end(tokens: Any, logits: Any) -> Any:
            if tokens.shape[0] - prompt_length < budget.limit:
                return logits
            written = tokens[prompt_length:]
            still_open = mx.all(written != budget.end_token)
            if budget.start_token is not None:
                # Without this, the end would land in the middle of a plain answer.
                still_open = still_open & mx.any(written == budget.start_token)
            forced = mx.where(
                mx.arange(logits.shape[-1]) == budget.end_token, 0.0, -mx.inf
            ).astype(logits.dtype)
            return mx.where(still_open, forced, logits)

        return force_end


class FinishedRow:
    """One finished request, cut out of the memory of its batch.

    The batch goes on writing into that memory, in place as long as nothing else holds
    on to it. So the rows that ended in a step are asked for with one call to send(),
    and what extract() still needs from the GPU is on its way by then.
    """

    def __init__(
        self,
        layers: Sequence[Any],
        index: int,
        *,
        mx: Any,
        plain_layer: type,
        row_layer: type,
    ) -> None:
        self._mx = mx
        self._row_layer = row_layer
        self._parts = [
            _PlainRow(
                layer.keys[index : index + 1, :, : layer._idx],
                layer.values[index : index + 1, :, : layer._idx],
                layer.left_padding[index],
            )
            if type(layer) is plain_layer and layer.keys is not None
            # Other kinds of memory are replaced, not written into, as the batch goes on.
            else _OtherRow(copy.copy(layer), index)
            for layer in layers
        ]

    @staticmethod
    def send(rows: Sequence["FinishedRow"]) -> None:
        """Start cutting the rows out. Handing work to the GPU costs per call, not per row."""
        plain = [list(part) for row in rows for part in row._parts if isinstance(part, _PlainRow)]
        if plain:
            rows[0]._mx.async_eval(plain)

    def extract(self) -> list[Any]:
        return self.extract_all([self])[0]

    @staticmethod
    def extract_all(rows: Sequence["FinishedRow"]) -> list[list[Any]]:
        """Each row as memory of its own, as mlx-lm cuts it out.

        Where a row begins in its block is a number on the GPU. Fetching the numbers of
        all layers and rows is one wait. The memory itself is not computed here.
        """
        plain = [part for row in rows for part in row._parts if isinstance(part, _PlainRow)]
        if plain:
            rows[0]._mx.eval([part.padding for part in plain])
        return [[row._layer(part) for part in row._parts] for row in rows]

    def _layer(self, part: Any) -> Any:
        if isinstance(part, _OtherRow):
            return part.layer.extract(part.index)
        padding = part.padding.item()
        layer = self._row_layer()
        layer.keys = self._mx.contiguous(part.keys[..., padding:, :])
        layer.values = self._mx.contiguous(part.values[..., padding:, :])
        layer.offset = layer.keys.shape[2]
        return layer


class _PlainRow(NamedTuple):
    keys: Any
    values: Any
    padding: Any


class _OtherRow(NamedTuple):
    layer: Any
    index: int


def _aligned_generation_batch(generate: Any) -> Any:
    class AlignedGenerationBatch(generate.GenerationBatch):
        # Set by a lane that looks after the rows of ended replies itself.
        keep_ended_rows = False

        def next(self) -> list[Any]:
            self._finishing = True
            try:
                responses = super().next()
            finally:
                self._finishing = False
            FinishedRow.send(
                [
                    response.prompt_cache
                    for response in responses
                    if isinstance(response.prompt_cache, FinishedRow)
                ]
            )
            return responses

        def extract_cache(self, index: int) -> Any:
            if getattr(self, "_finishing", False):
                return FinishedRow(
                    self.prompt_cache,
                    index,
                    mx=generate.mx,
                    plain_layer=generate.BatchKVCache,
                    row_layer=generate.KVCache,
                )
            return super().extract_cache(index)

        def settled(self) -> Any:
            return self

        def filter(self, keep: list[int]) -> None:
            if self.keep_ended_rows and getattr(self, "_finishing", False):
                return
            super().filter(keep)
            # mlx-lm keeps the empty entries of finished requests, which shifts
            # later requests away from their own penalties and thinking budget.
            if not any(self.logits_processors):
                self.logits_processors = [[] for _ in keep]

    return AlignedGenerationBatch


class _BatchedService:
    """Per-request view of a service whose decoding is shared with other requests."""

    supports_native_text_streaming = True

    def __init__(
        self,
        owner: "BatchedAccelerator",
        *,
        prompt_cache: PromptCacheSettings,
        cancel_event: Optional[threading.Event],
        stopped: Callable[[], bool],
    ) -> None:
        self._owner = owner
        self._prompt_cache = prompt_cache
        self._cancel_event = cancel_event
        self._stopped = stopped
        self.tokenizer = owner.service.tokenizer
        self.model = owner.service.model
        self.forward_calls = 0
        self.last_native_metrics: dict[str, Any] = {}

    def encode(self, text: str) -> tuple[int, ...]:
        with self._owner.tokenizer_lock:
            return self._owner.service.encode(text)

    def decode(self, tokens: Iterable[int], **options: Any) -> str:
        with self._owner.tokenizer_lock:
            return self._owner.service.decode(tokens, **options)

    def generate_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        stop_tokens: Optional[Iterable[int]] = None,
        on_tokens: Optional[Callable[[Sequence[int]], None]] = None,
        on_text: Optional[Callable[[str], None]] = None,
        generation_options: Optional[dict[str, Any]] = None,
    ) -> tuple[int, ...]:
        if not prompt_tokens or max_tokens <= 0:
            return ()
        stops = tuple(sorted({int(token) for token in stop_tokens or ()}))
        with self._owner.tokenizer_lock:
            guide = guide_for(self.tokenizer, generation_options, prompt_tokens, stops)
        request = BatchRequest(
            prompt=tuple(int(token) for token in prompt_tokens),
            max_tokens=max_tokens,
            stop_tokens=stops,
            generation_options=dict(generation_options or {}),
            prompt_cache=self._prompt_cache,
            guide=guide,
        )
        detokenizer = None if on_text is None else new_detokenizer(self.tokenizer)
        generated: list[int] = []
        cached = 0
        started = time.perf_counter()
        first_at: Optional[float] = None
        stream = self._owner.engine.stream(request, cancel_event=self._cancel_event)
        try:
            for event in stream:
                if first_at is None:
                    first_at = time.perf_counter()
                    cached = event.cached_prompt_tokens
                if event.token in stops:
                    break
                generated.append(event.token)
                self.forward_calls += 1
                if detokenizer is not None:
                    detokenizer.add_token(event.token)
                    segment = detokenizer.last_segment
                    if segment:
                        on_text(segment)
                        if self._stopped():
                            break
                elif on_tokens is not None:
                    on_tokens((event.token,))
        finally:
            stream.close()
        if detokenizer is not None:
            detokenizer.finalize()
            if detokenizer.last_segment:
                on_text(detokenizer.last_segment)
        finished = time.perf_counter()
        ttft = (first_at or finished) - started
        decode_seconds = max(0.0, finished - started - ttft)
        evaluated = len(request.prompt) - cached
        self.last_native_metrics = {
            "prompt_tokens": len(request.prompt),
            "prompt_eval_tokens": evaluated,
            "cached_prompt_tokens": cached,
            "prompt_eval_seconds": ttft,
            "generation_seconds": decode_seconds,
            "time_to_first_token_seconds": ttft,
            "prompt_tokens_per_second": evaluated / ttft if ttft > 0 else 0.0,
            "generation_tokens_per_second": (
                len(generated) / decode_seconds if decode_seconds > 0 else 0.0
            ),
            "prompt_cache_namespace": self._prompt_cache.namespace,
        }
        return tuple(generated)


class BatchedAccelerator:
    """Serve one loaded model to several requests at once."""

    def __init__(
        self,
        loader: Callable[[], Accelerator],
        *,
        max_batch: int,
        worker_name: str,
        backend_factory: Callable[..., BatchBackend] = MLXBatchBackend,
    ) -> None:
        self.engine = BatchEngine(max_batch=max_batch, name=worker_name)
        self.tokenizer_lock = threading.Lock()
        try:
            self._accelerator = self.engine.call(loader)
            self.engine.enable(backend_factory, self._accelerator.service)
        except BaseException:
            self.engine.close()
            raise
        try:
            # Built here once, so that the first reply does not wait for it.
            new_detokenizer(self.service.tokenizer)
        except AttributeError:
            pass

    @property
    def service(self) -> Any:
        return self._accelerator.service

    @property
    def prompt_service(self) -> Any:
        """Encode prompts without racing the requests already decoding."""
        return _BatchedService(
            self,
            prompt_cache=PromptCacheSettings(),
            cancel_event=None,
            stopped=lambda: False,
        )

    @property
    def concurrency(self) -> int:
        return self.engine.max_batch

    def generate(self, prompt: str, **options: Any) -> Any:
        return self._run("generate", prompt, **options)

    def generate_chat(self, messages: Sequence[dict[str, Any]], **options: Any) -> Any:
        return self._run("generate_chat", messages, **options)

    def with_settings(self, settings: DraftSettings) -> "BatchedAccelerator":
        """Share the engine while drafting with one request's settings."""
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        view._accelerator = self._accelerator.with_settings(settings)
        return view

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # One call per text lets active requests decode between them.
        embed = self.service.embed
        return [self.engine.call(embed, [text])[0] for text in texts]

    def batch_info(self) -> dict[str, Any]:
        return self.engine.snapshot()

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._accelerator, name)
        if not callable(attribute):
            return attribute
        return lambda *args, **kwargs: self.engine.call(attribute, *args, **kwargs)

    def close(self) -> None:
        self.engine.close()

    def _run(
        self,
        method: str,
        value: Any,
        *,
        prompt_cache: PromptCacheSettings = PromptCacheSettings(),
        cancel_event: Optional[threading.Event] = None,
        **options: Any,
    ) -> Any:
        if not self._can_batch(options):
            return self.engine.call(
                self._run_exclusive, method, value, prompt_cache, options
            )
        # The per-request accelerator reuses all prompt rendering, reasoning,
        # and stop-string handling; only token generation is shared.
        stopped = threading.Event()
        service = _BatchedService(
            self,
            prompt_cache=prompt_cache,
            cancel_event=cancel_event,
            stopped=stopped.is_set,
        )
        accelerator = Accelerator(service)
        accelerator.on_stop = stopped.set
        return getattr(accelerator, method)(value, **options)

    def _can_batch(self, options: dict[str, Any]) -> bool:
        if self.engine.backend is None:
            return False
        generation = options.get("generation_options") or {}
        if generation.get("seed") is not None and float(
            generation.get("temperature") or 0.0
        ):
            return False  # The random state is global; run alone to stay repeatable.
        return bool(generation) or not (
            options.get("context") or self._accelerator.context_texts
        )

    def _run_exclusive(
        self, method: str, value: Any, prompt_cache: PromptCacheSettings, options: dict[str, Any]
    ) -> Any:
        configure = getattr(self.service, "configure_native_prompt_cache", None)
        if callable(configure):
            configure(
                enabled=prompt_cache.enabled,
                max_size=prompt_cache.max_size,
                max_bytes=prompt_cache.max_bytes,
                namespace=prompt_cache.namespace,
            )
        return getattr(self._accelerator, method)(value, **options)


def _float(value: Any) -> Optional[float]:
    return None if value is None else float(value)
