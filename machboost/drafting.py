"""Faster replies while one request has the model to itself.

A small draft model guesses the next few tokens and the main model checks all of
them in one step. Only tokens the main model would have chosen itself are kept,
so answers do not change. Work goes back to the shared batch as soon as a second
request arrives, or when guessing is not paying off.
"""

from __future__ import annotations

from dataclasses import dataclass
import statistics
import time
from typing import Any, Callable, Optional, Protocol, Sequence


MAX_GUESSES = 4
# Guess only when it should beat normal decoding by this much, so measurement
# noise cannot make a reply slower.
MIN_GAIN = 1.05
# How often a guess is assumed right before a reply has shown its own rate.
# Measured: about 0.6 for prose, 0.75 for code, and 0.9 for structured data.
INITIAL_HIT_RATE = 0.65
HIT_RATE_MEMORY = 0.97
SECONDS_MEMORY = 0.9
# Normal steps to take after guessing stopped paying off; doubles each time.
PAUSE_STEPS = 32
MAX_PAUSE_STEPS = 512
MEASURED_STEPS = 8


class DraftModel(Protocol):
    """The model-specific half. Called only on the model thread."""

    def begin(self, caches: Sequence[Any]) -> None:
        """Take over the batch caches of the only running request."""

    def propose(self, token: int, count: int) -> Any:
        """Guess the ``count`` tokens that follow ``token``."""

    def evaluate(self, tokens: Any) -> Any:
        """Run the main model on one row of tokens and return its logits."""

    def keep(self, count: int) -> None:
        """Keep the first ``count`` evaluated tokens and forget the others."""

    def end(self) -> list[Any]:
        """Return the request's own caches, ready to be reused or batched."""


class GuessPlanner:
    """Choose how many tokens to guess from measured times and recent hits."""

    def __init__(self, seconds: Sequence[float]) -> None:
        # seconds[n] is the time of a round with n guesses; seconds[0] is a normal step.
        self.max_guesses = len(seconds) - 1
        self._measured = (seconds[0], (seconds[-1] - seconds[0]) / self.max_guesses)
        self.reset()

    def reset(self) -> None:
        """Start over for a new request, whose prompt may be longer or shorter."""
        self.step_seconds, self.guess_seconds = self._measured
        self.retry()

    def retry(self) -> None:
        self.hit_rate = INITIAL_HIT_RATE

    def count(self) -> int:
        """Return the fastest number of guesses, or 0 when a normal step is as good."""
        best, best_rate = 0, MIN_GAIN / self.step_seconds
        tokens = 1.0
        for guesses in range(1, self.max_guesses + 1):
            tokens += self.hit_rate**guesses
            rate = tokens / (self.step_seconds + guesses * self.guess_seconds)
            if rate > best_rate:
                best, best_rate = guesses, rate
        return best

    def record_step(self, seconds: float) -> None:
        self.step_seconds = _blend(self.step_seconds, seconds, SECONDS_MEMORY)

    def record_round(self, guesses: int, accepted: int, seconds: Optional[float]) -> None:
        if seconds is not None:
            self.guess_seconds = _blend(
                self.guess_seconds,
                max(0.0, seconds - self.step_seconds) / guesses,
                SECONDS_MEMORY,
            )
        # Guesses after the first wrong one were never tested.
        for index in range(min(guesses, accepted + 1)):
            self.hit_rate = _blend(self.hit_rate, float(index < accepted), HIT_RATE_MEMORY)


def _blend(old: float, new: float, memory: float) -> float:
    return memory * old + (1 - memory) * new


@dataclass(frozen=True)
class DraftRound:
    tokens: tuple[int, ...]
    accepted: int = 0
    finish_reason: Optional[str] = None
    # Set on the last round, for the prompt cache.
    context: tuple[int, ...] = ()
    caches: Optional[list[Any]] = None


class DraftSession:
    """One request that has moved out of the shared batch."""

    def __init__(self, model: DraftModel, batch: Any, stop_tokens: Sequence[int]) -> None:
        import mlx.core as mx

        self._mx = mx
        self._model = model
        self._batch = batch
        self._stops = frozenset(stop_tokens)
        self._sampler = batch.samplers[0] or batch.fallback_sampler
        self._processors = batch.logits_processors[0] or ()
        self._remaining = batch.max_tokens[0] - batch._num_tokens[0]
        # Chosen by the main model, but neither sent nor in the cache yet.
        self._pending = int(batch._next_tokens.item())
        self._started = False
        model.begin(batch.prompt_cache)
        batch.prompt_cache = []

    def step(self, guesses: int) -> DraftRound:
        token = self._pending
        if token in self._stops:
            return self._finish((token,), 0, "stop")
        if self._remaining <= 1:
            return self._finish((token,), 0, "length")
        # The draft model needs one step of the main model to start from.
        guesses = min(guesses, self._remaining - 1) if self._started else 0
        self._started = True
        mx = self._mx
        inputs = mx.array([[token]])
        if guesses:
            proposed = self._model.propose(token, guesses)
            inputs = mx.concatenate([inputs, proposed.astype(inputs.dtype)], axis=1)
        chosen = self._choose(self._model.evaluate(inputs)[0], inputs[0])
        mx.eval(chosen, inputs)
        chosen, tokens = chosen.tolist(), inputs[0].tolist()
        accepted = 0
        while accepted < guesses and chosen[accepted] == tokens[accepted + 1]:
            accepted += 1
        tokens = tokens[: accepted + 1]
        stop = next((i for i, item in enumerate(tokens) if item in self._stops), None)
        if stop is not None:
            tokens = tokens[: stop + 1]
        self._model.keep(len(tokens))
        self._batch.tokens[0].extend(tokens)
        self._batch._num_tokens[0] += len(tokens)
        self._remaining -= len(tokens)
        self._pending = chosen[accepted]
        if stop is not None:
            return self._finish(tuple(tokens), accepted, "stop")
        if self._remaining <= 0:
            return self._finish(tuple(tokens), accepted, "length")
        return DraftRound(tuple(tokens), accepted)

    def rejoin(self) -> None:
        """Move the request back into the shared batch, between two tokens."""
        mx, batch = self._mx, self._batch
        batch.prompt_cache = [cache.merge([cache]) for cache in self._model.end()]
        batch._next_tokens = mx.array([self._pending])
        # Only a caller that asks for probabilities reads these, and none does.
        batch._next_logprobs = [mx.zeros((1,))]
        batch._token_context = [type(batch._token_context[0])(batch.tokens[0])]

    def _finish(self, tokens: tuple[int, ...], accepted: int, reason: str) -> DraftRound:
        return DraftRound(
            tokens, accepted, reason, tuple(self._batch.tokens[0]), self._model.end()
        )

    def _choose(self, logits: Any, inputs: Any) -> Any:
        """Pick each next token exactly as the shared batch does."""
        mx = self._mx
        if self._processors:
            history = mx.concatenate([mx.array(self._batch.tokens[0], dtype=mx.int32), inputs])
            seen = len(self._batch.tokens[0])
            rows = []
            for index in range(logits.shape[0]):
                row = logits[index : index + 1]
                for process in self._processors:
                    row = process(history[: seen + index + 1], row)
                rows.append(row)
            logits = mx.concatenate(rows, axis=0)
        return self._sampler(logits - mx.logsumexp(logits, axis=-1, keepdims=True))


class SoloDrafting:
    """Decide, step by step, whether the only running request should use guesses."""

    def __init__(
        self,
        model: DraftModel,
        planner: GuessPlanner,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.model = model
        self.planner = planner
        self._clock = clock
        self._session: Optional[DraftSession] = None
        self._pause = 0
        self._next_pause = PAUSE_STEPS
        self._request: Any = None
        self._stepped_at: Optional[float] = None
        self._settled = False
        self._rounds = self._guessed = self._accepted = self._tokens = 0
        self._seconds = 0.0

    def step(self, batch: Any, request: Any) -> Optional[DraftRound]:
        """Return a finished round, or None when a normal step should run."""
        if request is not self._request:
            self._request = request
            # A few normal steps show how fast this prompt decodes without guesses.
            self._pause, self._next_pause = MEASURED_STEPS, PAUSE_STEPS
            self._stepped_at = None
            self.planner.reset()
        now = self._clock()
        if self._stepped_at is not None:
            self.planner.record_step(now - self._stepped_at)
            self._stepped_at = None
        if self._pause:
            self._pause -= 1
            self._stepped_at = now
            return None
        guesses = self.planner.count()
        if not guesses:
            self.rejoin()
            self._pause, self._next_pause = (
                self._next_pause,
                min(MAX_PAUSE_STEPS, self._next_pause * 2),
            )
            self.planner.retry()
            return None
        started = now
        if self._session is None:
            self._session = DraftSession(self.model, batch, request.stop_tokens)
            self._settled = False
            guesses = 0
        result = self._session.step(guesses)
        if result.finish_reason is not None:
            self._session = None
        elif guesses:
            seconds = self._clock() - started
            # The first round also pays for leaving the batch, which says nothing
            # about the rounds that follow.
            self.planner.record_round(
                guesses, result.accepted, seconds if self._settled else None
            )
            self._settled = True
            self._rounds += 1
            self._guessed += guesses
            self._accepted += result.accepted
            self._tokens += len(result.tokens)
            self._seconds += seconds
        return result

    def rejoin(self) -> None:
        """Hand the request back to the shared batch, if it has left it."""
        if self._session is not None:
            session, self._session = self._session, None
            session.rejoin()

    def drop(self) -> None:
        """Forget a request that was cancelled or failed."""
        if self._session is not None:
            self._session = None
            self.model.end()

    def snapshot(self) -> dict[str, Any]:
        return {
            "rounds": self._rounds,
            "guessed_tokens": self._guessed,
            "accepted_tokens": self._accepted,
            "acceptance": self._accepted / self._guessed if self._guessed else None,
            "tokens_per_second": self._tokens / self._seconds if self._seconds else None,
        }


def measure_round_seconds(
    model: DraftModel, batch: Any, normal_step: Callable[[], Any]
) -> list[float]:
    """Time a normal step and rounds with 1, 2, ... guesses on this Mac."""

    def typical(action: Callable[[], Any]) -> float:
        action()  # The first run of each shape also compiles it.
        samples = []
        for _ in range(MEASURED_STEPS):
            started = time.perf_counter()
            action()
            samples.append(time.perf_counter() - started)
        return statistics.median(samples)

    seconds = [typical(normal_step)]
    session = DraftSession(model, batch, stop_tokens=())
    session.step(0)
    for guesses in range(1, MAX_GUESSES + 1):
        seconds.append(typical(lambda: session.step(guesses)))
    session.rejoin()
    return seconds
