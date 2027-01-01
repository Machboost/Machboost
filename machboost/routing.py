"""Choose which MachBoost host serves a request, and recover when one fails.

``HostRouter`` is the decision interface. ``ScoredHostRouter`` implements it from
host snapshots and never performs I/O, so the command-line pool and the serving
gateway share one policy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import json
import math
import random
import statistics
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from .client import MachBoostAPIError, MachBoostClient
from .pool_settings import PoolSettings


@dataclass(frozen=True)
class HostTarget:
    id: str
    name: str
    endpoint: str
    api_token: Optional[str] = field(default=None, repr=False)


@dataclass(frozen=True)
class HostProbe:
    """One host as seen by one request."""

    target: HostTarget
    online: bool
    supports_model: bool
    model_loaded: bool
    round_trip_seconds: float
    active_requests: int = 0
    queued_requests: int = 0
    replicas: int = 1
    capacity: int = 1
    service_seconds: float = 0.75
    generation_tokens_per_second: float = 0.0
    # Part of the service time that a machine skips when it still has the conversation.
    prompt_seconds: float = 0.0
    score: float = float("inf")
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.target.id,
            "name": self.target.name,
            "endpoint": self.target.endpoint,
            "online": self.online,
            "supports_model": self.supports_model,
            "model_loaded": self.model_loaded,
            "round_trip_seconds": self.round_trip_seconds,
            "active_requests": self.active_requests,
            "queued_requests": self.queued_requests,
            "replicas": self.replicas,
            "capacity": self.capacity,
            "service_seconds": self.service_seconds,
            "generation_tokens_per_second": self.generation_tokens_per_second,
            "score": None if math.isinf(self.score) else self.score,
            "error": self.error,
        }


@dataclass(frozen=True)
class HostSnapshot:
    """Raw state from one health check, before it is matched to a model."""

    online: bool
    started_at: float
    metrics: dict[str, Any] = field(default_factory=dict)
    catalog: tuple[dict[str, Any], ...] = ()
    round_trip_seconds: float = 0.0
    error: Optional[str] = None
    # The host answered a liveness check but not a metrics request.
    stale: bool = False
    # Nothing is listening, so waiting for a second failed check adds nothing.
    refused: bool = False


@dataclass(frozen=True)
class RouteRequest:
    model: Optional[str]
    max_tokens: Optional[int] = None
    prompt_characters: int = 0
    # Longest shared prefix first. A follow-up looks these up in order.
    affinity_keys: tuple[str, ...] = ()
    # Keys that later turns of this conversation will look up.
    remember_keys: tuple[str, ...] = ()
    # Downloads and lookups can run on a host that lacks the model.
    require_support: bool = True


@dataclass(frozen=True)
class HostLease:
    id: int
    probe: HostProbe
    model: Optional[str] = None

    @property
    def target(self) -> HostTarget:
        return self.probe.target


class Outcome(Enum):
    SUCCESS = "success"
    HOST_FAILED = "host_failed"
    BUSY = "busy"
    DENIED = "denied"
    # The request is at fault, or its client left. The host is not.
    REQUEST_FAILED = "request_failed"
    # The host reported an error that either side may have caused.
    SUSPECT = "suspect"

    @property
    def retry_elsewhere(self) -> bool:
        return self in {
            Outcome.HOST_FAILED,
            Outcome.BUSY,
            Outcome.DENIED,
            Outcome.SUSPECT,
        }


BUSY_CODES = {"queue_full", "queue_timeout", "rate_limited", "concurrency_limited"}
DENIED_CODES = {"model_denied", "scope_denied"}


def classify_response(status: Optional[int], code: Optional[str] = None) -> Outcome:
    """Decide who is responsible for a failed response. No status means no response."""
    if status is None:
        return Outcome.HOST_FAILED
    if code in BUSY_CODES or status in {408, 425, 429}:
        return Outcome.BUSY
    if code in DENIED_CODES or status == 403:
        return Outcome.DENIED
    # A saved key the host no longer accepts fails every request, not just this one.
    if status == 401 or status >= 500:
        return Outcome.HOST_FAILED
    return Outcome.REQUEST_FAILED


def classify_exception(exc: BaseException) -> Outcome:
    if isinstance(exc, MachBoostAPIError):
        if exc.code == "stream_error":
            return Outcome.SUSPECT
        return classify_response(exc.status, exc.code)
    if isinstance(exc, OSError):
        return Outcome.HOST_FAILED
    return Outcome.REQUEST_FAILED


def expected_delay_score(
    *,
    round_trip_seconds: float,
    service_seconds: float,
    active_requests: int,
    queued_requests: int,
    replicas: int,
    reserved_requests: int,
    model_loaded: bool,
    capacity: Optional[int] = None,
    other_active_requests: int = 0,
    batch_slowdown: float = PoolSettings.batch_slowdown,
    cold_load_seconds: float = PoolSettings.cold_load_seconds,
) -> float:
    """Estimate seconds until a new request completes on a host.

    Requests that fit in the batch start at once but slow each other down.
    Requests beyond capacity wait for a slot.
    """
    slots = max(1, int(capacity or replicas or 1))
    service = max(0.05, float(service_seconds))
    demand = (
        max(0, int(active_requests))
        + max(0, int(queued_requests))
        + max(0, int(reserved_requests))
    )
    sharing = min(demand, slots - 1) + max(0, int(other_active_requests))
    per_request = service * (1.0 + max(0.0, batch_slowdown) * sharing)
    waiting = max(0, demand - slots + 1)
    cold_penalty = 0.0 if model_loaded else max(0.0, float(cold_load_seconds))
    return (
        max(0.0, float(round_trip_seconds))
        + per_request
        + waiting * per_request / slots
        + cold_penalty
    )


def conversation_affinity(
    model: str,
    system: Any,
    messages: Sequence[Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the keys to look up and the keys to remember for a conversation.

    A later turn repeats the earlier messages, so hashing each prefix finds the
    host that already holds the longest one.
    """
    digest = hashlib.sha256()
    digest.update(_canonical([model, system]))
    prefixes: list[str] = []
    first_user: Optional[int] = None
    for index, message in enumerate(messages):
        digest.update(_canonical(message))
        prefixes.append(digest.hexdigest())
        role = message.get("role") if isinstance(message, dict) else None
        if first_user is None and role == "user":
            first_user = index
    if not prefixes:
        return (), ()
    if first_user is None:
        first_user = 0
    remember = tuple(dict.fromkeys((prefixes[-1], prefixes[first_user])))
    # Keys before the first user turn cover only shared instructions, and an
    # opening turn has no history, so neither should pin a request to a host.
    if first_user == len(prefixes) - 1:
        return (), remember
    return tuple(reversed(prefixes[first_user:])), remember


def _canonical(value: Any) -> bytes:
    return json.dumps(
        _without_cache_markers(value), sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")


def _without_cache_markers(value: Any) -> Any:
    # Clients move these markers between turns without changing the prompt.
    if isinstance(value, dict):
        return {
            key: _without_cache_markers(item)
            for key, item in value.items()
            if key != "cache_control"
        }
    if isinstance(value, (list, tuple)):
        return [_without_cache_markers(item) for item in value]
    return value


class HostRouter(ABC):
    """Select hosts and learn from what happened to each request."""

    @abstractmethod
    def set_targets(self, targets: Sequence[HostTarget]) -> None: ...

    @abstractmethod
    def observe(self, target_id: str, snapshot: HostSnapshot) -> None: ...

    @abstractmethod
    def ranked(self, request: RouteRequest) -> list[HostProbe]:
        """Return every host, best first, including those that cannot serve it."""

    @abstractmethod
    def select(
        self, request: RouteRequest, *, exclude: Sequence[str] = ()
    ) -> Optional[HostLease]: ...

    @abstractmethod
    def report(self, lease: HostLease, outcome: Outcome) -> None: ...

    @abstractmethod
    def release(self, lease: HostLease) -> None: ...

    @abstractmethod
    def silent_seconds(self, target_id: str) -> float:
        """Return how long a host has failed to answer health checks."""


@dataclass
class _HostState:
    target: HostTarget
    snapshot: Optional[HostSnapshot] = None
    round_trip: Optional[float] = None
    missed: int = 0
    answered_at: float = 0.0
    failures: int = 0
    cooldown_until: float = 0.0
    # Until `full_until`, this host accepts no more than `room` of our requests.
    room: int = 0
    full_until: float = 0.0
    denied: dict[str, float] = field(default_factory=dict)
    leases: dict[int, float] = field(default_factory=dict)
    # Own requests that the latest snapshot counted and that have since ended.
    finished_since_snapshot: int = 0

    def is_full(self, now: float) -> bool:
        return now < self.full_until and len(self.leases) >= self.room

    def demand(self, active: int, queued: int) -> int:
        """Combine the host's own count with reservations it has not seen yet."""
        sampled = self.snapshot.started_at if self.snapshot is not None else -math.inf
        seen = sum(1 for started in self.leases.values() if started < sampled)
        unseen = len(self.leases) - seen
        return max(active + queued - self.finished_since_snapshot, seen) + unseen


class ScoredHostRouter(HostRouter):
    def __init__(
        self,
        targets: Sequence[HostTarget] = (),
        *,
        settings: Optional[PoolSettings] = None,
        clock: Callable[[], float] = time.monotonic,
        choose: Callable[[Sequence[HostProbe]], HostProbe] = random.choice,
    ) -> None:
        self.settings = settings or PoolSettings()
        self.clock = clock
        self._choose = choose
        self._lock = threading.RLock()
        self._room_made = threading.Condition(self._lock)
        self._hosts: dict[str, _HostState] = {}
        self._next_lease = 0
        self._affinity: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self.set_targets(targets)

    def set_targets(self, targets: Sequence[HostTarget]) -> None:
        with self._lock:
            hosts: dict[str, _HostState] = {}
            for target in targets:
                state = self._hosts.get(target.id)
                if state is None or state.target != target:
                    state = _HostState(target=target, answered_at=self.clock())
                hosts[target.id] = state
            self._hosts = hosts

    def observe(self, target_id: str, snapshot: HostSnapshot) -> None:
        with self._lock:
            state = self._hosts.get(target_id)
            if state is None:
                return
            previous = state.snapshot
            if snapshot.online:
                state.missed = 0
                state.answered_at = self.clock()
                if snapshot.stale:
                    if previous is not None and previous.online:
                        return
                    if previous is not None:
                        snapshot = replace(
                            snapshot, metrics=previous.metrics, catalog=previous.catalog
                        )
                else:
                    observed = max(0.0, snapshot.round_trip_seconds)
                    state.round_trip = (
                        observed
                        if state.round_trip is None
                        else state.round_trip * 0.7 + observed * 0.3
                    )
                state.snapshot = snapshot
                state.finished_since_snapshot = 0
                return
            state.missed += 1
            if (
                previous is not None
                and previous.online
                and not snapshot.refused
                and state.missed < self.settings.offline_after
            ):
                return
            state.snapshot = replace(
                snapshot, catalog=previous.catalog if previous is not None else ()
            )
            state.finished_since_snapshot = 0

    def ranked(self, request: RouteRequest) -> list[HostProbe]:
        with self._lock:
            return sorted(
                self._score(request), key=lambda item: (item.score, item.target.name.lower())
            )

    def select(
        self, request: RouteRequest, *, exclude: Sequence[str] = ()
    ) -> Optional[HostLease]:
        excluded = set(exclude)
        # Ranking and reservation must be one decision. Otherwise concurrent
        # requests can all observe the same idle host before any is counted.
        with self._lock:
            now = self.clock()
            usable = [
                probe
                for probe in self.ranked(request)
                if probe.target.id not in excluded
                and probe.online
                and (probe.supports_model or not request.require_support)
                and self._hosts[probe.target.id].denied.get(request.model or "", 0.0) <= now
            ]
            if not usable:
                return None
            usable = [item for item in usable if not self._hosts[item.target.id].is_full(now)]
            if not usable:
                return None
            ready = [
                probe
                for probe in usable
                if self._hosts[probe.target.id].cooldown_until <= now
            ]
            if ready:
                selected = self._prefer_affinity(request, ready) or self._pick(ready)
            else:
                # Trying a recently failed host beats refusing outright.
                selected = min(
                    usable, key=lambda item: self._hosts[item.target.id].cooldown_until
                )
            lease = HostLease(id=self._next_lease, probe=selected, model=request.model)
            self._next_lease += 1
            self._hosts[selected.target.id].leases[lease.id] = now
            self._remember(request.remember_keys, selected.target.id, now)
            return lease

    def wait_for_room(
        self, request: RouteRequest, seconds: float, *, exclude: Sequence[str] = ()
    ) -> bool:
        """Wait until a full host may have room. False when no host is merely full."""
        with self._lock:
            now = self.clock()
            full = [
                state.full_until - now
                for probe in self.ranked(request)
                for state in (self._hosts[probe.target.id],)
                if probe.target.id not in exclude
                and probe.online
                and (probe.supports_model or not request.require_support)
                and state.denied.get(request.model or "", 0.0) <= now
                and state.is_full(now)
            ]
            if not full:
                return False
            self._room_made.wait(max(0.0, min(seconds, *full)))
            return True

    def report(self, lease: HostLease, outcome: Outcome) -> None:
        with self._lock:
            state = self._hosts.get(lease.target.id)
            if state is None:
                return
            now = self.clock()
            if outcome is Outcome.SUCCESS:
                state.failures = 0
                state.cooldown_until = 0.0
            elif outcome is Outcome.HOST_FAILED:
                if state.cooldown_until > now:
                    return  # Requests that failed together are one failure.
                state.failures += 1
                state.cooldown_until = now + min(
                    self.settings.cooldown_max,
                    self.settings.cooldown_seconds * 2 ** min(16, state.failures - 1),
                )
            elif outcome is Outcome.BUSY:
                # It is healthy, and took as many requests as it has of ours right now. The
                # refused one may still hold its lease here.
                state.room = len(state.leases.keys() - {lease.id})
                state.full_until = now + (
                    self.settings.full_ttl if state.room else self.settings.busy_cooldown
                )
            elif outcome is Outcome.DENIED:
                state.denied[lease.model or ""] = now + self.settings.denied_ttl

    def release(self, lease: HostLease) -> None:
        with self._lock:
            state = self._hosts.get(lease.target.id)
            started = state.leases.pop(lease.id, None) if state is not None else None
            if (
                started is not None
                and state.snapshot is not None
                and started < state.snapshot.started_at
            ):
                state.finished_since_snapshot += 1
            self._room_made.notify_all()

    def silent_seconds(self, target_id: str) -> float:
        with self._lock:
            state = self._hosts.get(target_id)
            if state is None:
                return math.inf
            return self.clock() - state.answered_at if state.missed else 0.0

    def targets(self) -> tuple[HostTarget, ...]:
        with self._lock:
            return tuple(state.target for state in self._hosts.values())

    def snapshots(self) -> list[tuple[HostTarget, Optional[HostSnapshot]]]:
        with self._lock:
            return [(state.target, state.snapshot) for state in self._hosts.values()]

    def host_status(self, request: RouteRequest) -> list[dict[str, Any]]:
        with self._lock:
            now = self.clock()
            return [
                {
                    **probe.to_dict(),
                    "reserved_requests": len(state.leases),
                    "failures": state.failures,
                    "cooldown_seconds": max(0.0, state.cooldown_until - now),
                }
                for probe in self.ranked(request)
                for state in (self._hosts[probe.target.id],)
            ]

    def _pick(self, ready: Sequence[HostProbe]) -> HostProbe:
        # Independent clients see the same scores. Choosing at random among
        # near-equal hosts keeps them from all picking the same one.
        best = ready[0].score
        margin = max(self.settings.tie_seconds, best * self.settings.tie_ratio)
        return self._choose([probe for probe in ready if probe.score <= best + margin])

    def _prefer_affinity(
        self, request: RouteRequest, ready: Sequence[HostProbe]
    ) -> Optional[HostProbe]:
        now = self.clock()
        for key in request.affinity_keys:
            host_id, expires_at = self._affinity.get(key, ("", 0.0))
            if expires_at <= now:
                continue
            probe = next((item for item in ready if item.target.id == host_id), None)
            if probe is None:
                return None
            # It does not have to read the conversation again, and the others do.
            margin = self.settings.affinity_margin + probe.prompt_seconds
            return probe if probe.score <= ready[0].score + margin else None
        return None

    def _remember(self, keys: Sequence[str], host_id: str, now: float) -> None:
        for key in keys:
            self._affinity[key] = (host_id, now + self.settings.affinity_ttl)
            self._affinity.move_to_end(key)
        while len(self._affinity) > self.settings.affinity_size:
            self._affinity.popitem(last=False)

    def _score(self, request: RouteRequest) -> list[HostProbe]:
        views = [
            _HostView.build(state, request, self.settings, same_as)
            for state, same_as in self._with_duplicates()
        ]

        # A host without history is assumed typical, not fast.
        def typical(values: Iterator[Optional[float]], default: float) -> float:
            known = [value for value in values if value is not None]
            return statistics.median(known) if known else default

        online = [view for view in views if view.online]
        writing = typical(
            (view.service_seconds for view in online), self.settings.default_service_seconds
        )
        reading = typical(
            (view.prompt_tokens_per_second for view in online),
            self.settings.prefill_tokens_per_second,
        )
        tokens = request.prompt_characters / self.settings.characters_per_token
        return [view.probe(writing, tokens, reading, self.settings) for view in views]

    def _with_duplicates(self) -> Iterator[tuple[_HostState, Optional[str]]]:
        """Each host, and the name of an earlier one that leads to the same server.

        A Mac saved by name and by address would otherwise get twice its share.
        """
        seen: dict[str, str] = {}
        for state in self._hosts.values():
            snapshot = state.snapshot
            instance = snapshot.metrics.get("instance") if snapshot and snapshot.online else None
            yield state, seen.get(instance) if instance else None
            if instance:
                seen.setdefault(instance, state.target.name)


@dataclass(frozen=True)
class _HostView:
    """A snapshot matched to one request's model."""

    state: _HostState
    online: bool
    supported: bool
    loaded: bool
    active: int
    queued: int
    other_active: int
    replicas: int
    capacity: int
    service_seconds: Optional[float]
    tokens_per_second: float
    prompt_tokens_per_second: Optional[float]
    same_as: Optional[str]

    @classmethod
    def build(
        cls,
        state: _HostState,
        request: RouteRequest,
        settings: PoolSettings,
        same_as: Optional[str] = None,
    ) -> _HostView:
        snapshot = state.snapshot
        metrics = snapshot.metrics if snapshot is not None else {}
        catalog = snapshot.catalog if snapshot is not None else ()
        rows = [dict(row) for row in metrics.get("models") or ()]
        names = equivalent_model_names(request.model, catalog)
        loaded = [row for row in rows if request.model is None or _row_names(row) & names]
        listed = [row for row in catalog if _row_names(row) & names]
        supported = (
            request.model is None
            or (bool(loaded) and not listed)
            or any(
                bool(row.get("cached")) and str(row.get("support") or "ready") == "ready"
                for row in listed
            )
        )
        schedulers = [dict(row.get("scheduler") or {}) for row in loaded]
        total = dict(metrics.get("scheduler") or {})
        active = sum(_integer(item.get("active_requests")) for item in schedulers)
        queued = sum(_integer(item.get("queued_requests")) for item in schedulers)
        replicas = sum(
            max(1, _integer(item.get("replicas") or row.get("replicas")))
            for item, row in zip(schedulers, loaded)
        )
        # Hosts older than continuous batching report replicas only.
        capacity = sum(
            max(1, _integer(item.get("capacity") or item.get("replicas") or row.get("replicas")))
            for item, row in zip(schedulers, loaded)
        )
        service, rate, reading = _service_estimate(metrics, names, request, settings)
        return cls(
            state=state,
            online=bool(snapshot is not None and snapshot.online and same_as is None),
            supported=supported,
            loaded=bool(loaded),
            active=active,
            queued=queued,
            other_active=max(0, _integer(total.get("active_requests")) - active),
            replicas=max(1, replicas),
            capacity=max(1, capacity),
            service_seconds=service,
            tokens_per_second=rate,
            prompt_tokens_per_second=reading,
            same_as=same_as,
        )

    def probe(
        self,
        typical_service: float,
        prompt_tokens: float,
        typical_reading: float,
        settings: PoolSettings,
    ) -> HostProbe:
        reading = prompt_tokens / (self.prompt_tokens_per_second or typical_reading)
        service = typical_service if self.service_seconds is None else self.service_seconds
        round_trip = self.state.round_trip or 0.0
        snapshot = self.state.snapshot
        # Reading this prompt delays only this request, not the ones already waiting.
        score = (
            reading
            + expected_delay_score(
                round_trip_seconds=round_trip,
                service_seconds=service,
                active_requests=self.state.demand(self.active, self.queued),
                queued_requests=0,
                replicas=self.replicas,
                capacity=self.capacity,
                reserved_requests=0,
                other_active_requests=self.other_active,
                model_loaded=self.loaded,
                batch_slowdown=settings.batch_slowdown,
                cold_load_seconds=settings.cold_load_seconds,
            )
            if self.online
            else math.inf
        )
        return HostProbe(
            target=self.state.target,
            online=self.online,
            supports_model=self.online and self.supported,
            model_loaded=self.online and self.loaded,
            round_trip_seconds=round_trip,
            active_requests=self.active,
            queued_requests=self.queued,
            replicas=self.replicas,
            capacity=self.capacity,
            service_seconds=service,
            generation_tokens_per_second=self.tokens_per_second,
            prompt_seconds=reading,
            score=score,
            error=(
                f"the same server as {self.same_as}"
                if self.same_as is not None
                else snapshot.error if snapshot is not None else "not checked yet"
            ),
        )


def _service_estimate(
    metrics: Mapping[str, Any],
    names: set[str],
    request: RouteRequest,
    settings: PoolSettings,
) -> tuple[Optional[float], float, Optional[float]]:
    """Seconds to write a typical answer, and the tokens a second for writing and reading."""
    operations = dict(metrics.get("operations") or {})
    by_model = operations.get("by_model")
    if not isinstance(by_model, dict):
        # Older hosts report one latency for all of their work.
        latency = dict(operations.get("latency_seconds") or {}).get("p50")
        rate = float(operations.get("generation_tokens_per_second") or 0.0)
        return (float(latency) if latency else None), rate, None
    rows = [
        dict(row)
        for name, row in by_model.items()
        if request.model is None or _normalized(name) in names
    ]
    rows = [row for row in rows if float(row.get("tokens_per_second") or 0.0) > 0]
    if not rows:
        return None, 0.0, None
    row = max(rows, key=lambda row: _integer(row.get("requests")))
    rate = float(row["tokens_per_second"])
    tokens = settings.expected_output_tokens
    if request.max_tokens is not None and request.max_tokens > 0:
        tokens = min(tokens, request.max_tokens)
    return max(1, tokens) / rate, rate, float(row.get("prompt_tokens_per_second") or 0.0) or None


def equivalent_model_names(
    model: Optional[str], catalog: Sequence[Mapping[str, Any]]
) -> set[str]:
    """Return every name a host may use for a model.

    Clients ask for an alias, while a host lists resident models by repository.
    """
    if model is None:
        return set()
    names = {_normalized(model)}
    for row in catalog:
        row_names = _row_names(row)
        if _normalized(model) in row_names:
            names |= row_names
    return names


def _row_names(row: Mapping[str, Any]) -> set[str]:
    values = (row.get(key) for key in ("name", "model", "repository", "requested_model"))
    return {_normalized(value) for value in values if value}


def _normalized(value: Any) -> str:
    return str(value).strip().removesuffix(":latest")


def _integer(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def probe_host(
    client: MachBoostClient,
    *,
    catalog: Optional[Sequence[dict[str, Any]]] = None,
    clock: Callable[[], float] = time.monotonic,
) -> HostSnapshot:
    """Check one host. Pass a recent catalog to skip fetching it again."""
    started = clock()
    try:
        metrics = client.metrics()
        elapsed = clock() - started
        rows = client.catalog() if catalog is None else catalog
    except Exception as exc:
        # Loading a model can block metrics on a host that is otherwise well.
        if isinstance(exc, MachBoostAPIError) and exc.code == "timeout":
            try:
                if client.health().get("status") == "ok":
                    return HostSnapshot(online=True, started_at=started, stale=True)
            except Exception:
                pass
        return HostSnapshot(
            online=False,
            started_at=started,
            round_trip_seconds=max(0.0, clock() - started),
            error=str(exc),
            refused=isinstance(exc, MachBoostAPIError) and exc.code == "connection_refused",
        )
    return HostSnapshot(
        online=True,
        started_at=started,
        metrics=dict(metrics),
        catalog=tuple(dict(row) for row in rows),
        round_trip_seconds=max(0.0001, elapsed),
    )


class MachBoostHostPool:
    """Route client calls across hosts, failing over before any output."""

    def __init__(
        self,
        targets: Sequence[HostTarget],
        *,
        timeout: float = 300.0,
        probe_ttl: Optional[float] = None,
        cooldown_seconds: Optional[float] = None,
        settings: Optional[PoolSettings] = None,
        clock: Callable[[], float] = time.monotonic,
        client_factory: Callable[..., MachBoostClient] = MachBoostClient,
        router: Optional[ScoredHostRouter] = None,
    ) -> None:
        if not targets:
            raise ValueError("at least one MachBoost host is required")
        overrides: dict[str, Any] = {
            # Checks happen on demand here, so one failure must be decisive.
            "offline_after": 1,
        }
        if probe_ttl is not None:
            overrides["probe_ttl"] = max(0.0, float(probe_ttl))
        if cooldown_seconds is not None:
            overrides["cooldown_seconds"] = max(0.0, float(cooldown_seconds))
        self.settings = replace(settings or PoolSettings.from_env(), **overrides)
        self.targets = tuple(targets)
        self.timeout = float(timeout)
        self.clock = clock
        self.router = router or ScoredHostRouter(settings=self.settings, clock=clock)
        self.router.set_targets(self.targets)
        self._probe_clients = {}
        self._clients = {}
        for target in self.targets:
            # An empty token stops the client from sending this Mac's own
            # MACHBOOST_API_TOKEN to a host that has no saved key.
            token = target.api_token or ""
            self._probe_clients[target.id] = client_factory(
                target.endpoint,
                timeout=min(self.timeout, self.settings.probe_timeout),
                api_token=token,
            )
            client = client_factory(target.endpoint, timeout=self.timeout, api_token=token)
            client.connect_timeout = min(self.timeout, self.settings.connect_timeout)
            self._clients[target.id] = client
        self._refresh_lock = threading.Lock()
        self._refreshed_at: Optional[float] = None
        self.last_route: Optional[HostProbe] = None

    @property
    def endpoint(self) -> str:
        route = self.last_route
        return route.target.endpoint if route is not None else "machboost://auto"

    def is_healthy(self) -> bool:
        return any(probe.online for probe in self.probe())

    def refresh(self, *, force: bool = False) -> None:
        with self._refresh_lock:
            now = self.clock()
            if (
                not force
                and self._refreshed_at is not None
                and now - self._refreshed_at < self.settings.probe_ttl
            ):
                return
            with ThreadPoolExecutor(max_workers=len(self.targets)) as executor:
                snapshots = executor.map(
                    lambda target: probe_host(self._probe_clients[target.id], clock=self.clock),
                    self.targets,
                )
                for target, snapshot in zip(self.targets, snapshots):
                    self.router.observe(target.id, snapshot)
            self._refreshed_at = self.clock()

    def probe(self, model: Optional[str] = None, *, force: bool = False) -> list[HostProbe]:
        self.refresh(force=force)
        return self.router.ranked(RouteRequest(model=model))

    def ranked(self, model: str, *, exclude: Sequence[str] = ()) -> list[HostProbe]:
        excluded = set(exclude)
        return [
            probe
            for probe in self.probe(model)
            if probe.target.id not in excluded and probe.online and probe.supports_model
        ]

    def chat(self, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[dict[str, Any]]:
        lookup, remember = conversation_affinity(model, None, messages)
        return self._stream_with_failover("chat", model, messages, kwargs, lookup, remember)

    def generate(self, model: str, prompt: str, **kwargs: Any) -> Iterator[dict[str, Any]]:
        return self._stream_with_failover("generate", model, prompt, kwargs)

    def load(self, model: str, **kwargs: Any) -> dict[str, Any]:
        return self._call_with_failover("load", model, model, kwargs)

    def show(self, model: str, **kwargs: Any) -> dict[str, Any]:
        return self._call_with_failover("show", model, model, kwargs, require_support=False)

    def pull(self, model: str, **kwargs: Any) -> Any:
        return self._call_with_failover("pull", model, model, kwargs, require_support=False)

    def ps(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        for target in self.targets:
            try:
                rows = self._probe_clients[target.id].ps()
            except MachBoostAPIError:
                continue
            for row in rows:
                models.append(
                    {
                        **row,
                        "fabric_host_id": target.id,
                        "fabric_host_name": target.name,
                        "fabric_endpoint": target.endpoint,
                    }
                )
        return models

    def stop(self, model: Optional[str] = None) -> dict[str, Any]:
        if model and self.last_route is not None:
            return self._clients[self.last_route.target.id].stop(model)
        stopped = 0
        for client in self._clients.values():
            try:
                stopped += int(client.stop(model).get("unloaded") or 0)
            except MachBoostAPIError:
                continue
        return {"unloaded": stopped}

    def route_status(self, model: Optional[str] = None) -> dict[str, Any]:
        probes = self.probe(model, force=True)
        selected = next(
            (probe for probe in probes if probe.online and (model is None or probe.supports_model)),
            None,
        )
        return {
            "schema": "machboost.host_pool.v1",
            "model": model,
            "selected": selected.target.id if selected else None,
            "hosts": [probe.to_dict() for probe in probes],
        }

    def _stream_with_failover(
        self,
        method: str,
        model: str,
        argument: Any,
        kwargs: dict[str, Any],
        affinity_keys: tuple[str, ...] = (),
        remember_keys: tuple[str, ...] = (),
    ) -> Iterator[dict[str, Any]]:
        if explicit := kwargs.get("affinity_key"):
            affinity_keys = remember_keys = (f"client:{model}:{explicit}",)
        options = dict(kwargs.get("options") or {})
        request = RouteRequest(
            model=model,
            max_tokens=_integer(options.get("num_predict") or options.get("max_tokens")) or None,
            prompt_characters=len(str(argument)),
            affinity_keys=affinity_keys,
            remember_keys=remember_keys,
        )
        attempted: list[str] = []
        suspects: list[HostLease] = []
        last_error: Optional[Exception] = None
        deadline = self.clock() + self.settings.busy_wait
        while True:
            self.refresh()
            lease = self.router.select(request, exclude=attempted)
            if lease is None and self._waited(request, attempted, deadline):
                continue
            if lease is None:
                if last_error is not None:
                    raise last_error
                raise MachBoostAPIError(
                    f"no healthy MachBoost host has {model} ready", code="no_host"
                )
            attempted.append(lease.target.id)
            emitted = False
            try:
                for row in getattr(self._clients[lease.target.id], method)(
                    model, argument, **kwargs
                ):
                    if not emitted:
                        emitted = True
                        self.last_route = lease.probe
                    if row.get("done"):
                        row = dict(row)
                        extension = dict(row.get("machboost") or {})
                        extension["fabric"] = self._route_payload(lease.probe, attempted)
                        row["machboost"] = extension
                    yield row
                self._succeeded(lease, suspects)
                return
            except Exception as exc:
                last_error = exc
                outcome = self._failed(lease, exc, suspects)
                if emitted or not outcome.retry_elsewhere:
                    raise
                if outcome is Outcome.BUSY:
                    attempted.remove(lease.target.id)
            finally:
                self.router.release(lease)

    def _call_with_failover(
        self,
        method: str,
        model: str,
        argument: Any,
        kwargs: dict[str, Any],
        *,
        require_support: bool = True,
    ) -> dict[str, Any]:
        attempted: list[str] = []
        suspects: list[HostLease] = []
        last_error: Optional[Exception] = None
        deadline = self.clock() + self.settings.busy_wait
        request = RouteRequest(model=model, require_support=require_support)
        while True:
            self.refresh()
            lease = self.router.select(request, exclude=attempted)
            if lease is None and self._waited(request, attempted, deadline):
                continue
            if lease is None:
                raise last_error or MachBoostAPIError(
                    "no healthy MachBoost host is reachable", code="no_host"
                )
            attempted.append(lease.target.id)
            try:
                value = getattr(self._clients[lease.target.id], method)(argument, **kwargs)
                self.last_route = lease.probe
                if require_support:
                    self._succeeded(lease, suspects)
                return value
            except Exception as exc:
                last_error = exc
                outcome = self._failed(lease, exc, suspects)
                if not outcome.retry_elsewhere:
                    raise
                if outcome is Outcome.BUSY:
                    attempted.remove(lease.target.id)
            finally:
                self.router.release(lease)

    def _waited(
        self, request: RouteRequest, attempted: Sequence[str], deadline: float
    ) -> bool:
        remaining = deadline - self.clock()
        return remaining > 0 and self.router.wait_for_room(request, remaining, exclude=attempted)

    def _succeeded(self, lease: HostLease, suspects: Sequence[HostLease]) -> None:
        self.router.report(lease, Outcome.SUCCESS)
        # The same request worked here, so the earlier host was at fault.
        for suspect in suspects:
            self.router.report(suspect, Outcome.HOST_FAILED)

    def _failed(
        self, lease: HostLease, exc: Exception, suspects: list[HostLease]
    ) -> Outcome:
        outcome = classify_exception(exc)
        if outcome is Outcome.SUSPECT:
            suspects.append(lease)
        self.router.report(lease, outcome)
        return outcome

    @staticmethod
    def _route_payload(probe: HostProbe, attempted: Sequence[str]) -> dict[str, Any]:
        return {
            "schema": "machboost.fabric.route.v1",
            "host_id": probe.target.id,
            "host_name": probe.target.name,
            "endpoint": probe.target.endpoint,
            "expected_delay_seconds": probe.score,
            "round_trip_seconds": probe.round_trip_seconds,
            "model_loaded": probe.model_loaded,
            "active_requests": probe.active_requests,
            "queued_requests": probe.queued_requests,
            "attempts": len(attempted),
        }
