from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import threading
import time
from typing import Any, Callable, Iterator, Optional, Sequence


# The pool closed because its idle model was unloaded, so a request may load it again.
EVICTED_REASON = "model_evicted"


class RequestAdmissionError(RuntimeError):
    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ReplicaLease:
    index: int
    resource: Any
    queue_wait_seconds: float


@dataclass(frozen=True)
class _Waiter:
    ticket: int
    tenant_key: Optional[str]


class ReplicaPool:
    def __init__(
        self,
        resources: Sequence[Any],
        *,
        max_queue: int = 64,
        queue_timeout: float = 300.0,
        capacity: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not resources:
            raise ValueError("replica pool requires at least one resource")
        if max_queue < 0:
            raise ValueError("max_queue cannot be negative")
        if math.isnan(float(queue_timeout)):
            raise ValueError("queue_timeout cannot be NaN")
        if capacity < 1:
            raise ValueError("replica capacity must be positive")
        self.resources = tuple(resources)
        self.capacity = int(capacity)
        self.max_queue = int(max_queue)
        self.queue_timeout = float(queue_timeout)
        self.clock = clock
        self._condition = threading.Condition(threading.RLock())
        self._active = [0 for _ in self.resources]
        self._waiters: deque[_Waiter] = deque()
        self._next_ticket = 0
        self._last_tenant: Optional[str] = None
        self._closed = False
        self._closed_reason = "scheduler_closed"
        self._accepted = 0
        self._completed = 0
        self._rejected = 0
        self._timed_out = 0
        self._max_active = 0
        self._max_queued = 0
        self._queue_wait_total = 0.0
        self._worker_requests = [0 for _ in self.resources]

    @contextmanager
    def slot(
        self,
        *,
        affinity_key: Optional[str] = None,
        tenant_key: Optional[str] = None,
        timeout: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[ReplicaLease]:
        lease = self.acquire(
            affinity_key=affinity_key,
            tenant_key=tenant_key,
            timeout=timeout,
            cancel_event=cancel_event,
        )
        try:
            yield lease
        finally:
            self.release(lease.index)

    def acquire(
        self,
        *,
        affinity_key: Optional[str] = None,
        tenant_key: Optional[str] = None,
        timeout: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> ReplicaLease:
        started = self.clock()
        wait_timeout = self.queue_timeout if timeout is None else float(timeout)
        deadline = None if wait_timeout < 0 else started + wait_timeout
        preferred = self._preferred_index(affinity_key)
        ticket: Optional[int] = None

        with self._condition:
            if cancel_event is not None and cancel_event.is_set():
                raise RequestAdmissionError(
                    "request cancelled",
                    reason="request_cancelled",
                )
            if self._closed:
                raise RequestAdmissionError(
                    "model scheduler is shutting down",
                    reason=self._closed_reason,
                )
            if self._waiters or not self._has_capacity():
                if len(self._waiters) >= self.max_queue:
                    self._rejected += 1
                    raise RequestAdmissionError(
                        "model request queue is full",
                        reason="queue_full",
                    )
                ticket = self._next_ticket
                self._next_ticket += 1
                waiter = _Waiter(ticket=ticket, tenant_key=tenant_key)
                self._waiters.append(waiter)
                self._max_queued = max(self._max_queued, len(self._waiters))

                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        self._remove_waiter(ticket)
                        self._condition.notify_all()
                        raise RequestAdmissionError(
                            "request cancelled",
                            reason="request_cancelled",
                        )
                    if self._closed:
                        self._remove_waiter(ticket)
                        raise RequestAdmissionError(
                            "model scheduler is shutting down",
                            reason="scheduler_closed",
                        )
                    if self._next_waiter_ticket() == ticket and self._has_capacity():
                        self._remove_waiter(ticket)
                        break
                    remaining = None if deadline is None else deadline - self.clock()
                    if remaining is not None and remaining <= 0:
                        self._remove_waiter(ticket)
                        self._timed_out += 1
                        self._condition.notify_all()
                        raise RequestAdmissionError(
                            "timed out waiting for an inference replica",
                            reason="queue_timeout",
                        )
                    poll_interval = 0.1
                    self._condition.wait(
                        poll_interval if remaining is None else min(remaining, poll_interval)
                    )

            index = self._select_available(preferred)
            self._active[index] += 1
            self._last_tenant = tenant_key
            self._accepted += 1
            self._worker_requests[index] += 1
            self._max_active = max(self._max_active, sum(self._active))
            queue_wait = max(0.0, self.clock() - started) if ticket is not None else 0.0
            self._queue_wait_total += queue_wait
            self._condition.notify_all()
            return ReplicaLease(
                index=index,
                resource=self.resources[index],
                queue_wait_seconds=queue_wait,
            )

    def release(self, index: int) -> None:
        with self._condition:
            if not 0 <= index < len(self._active) or not self._active[index]:
                raise RuntimeError(f"replica {index} is not active")
            self._active[index] -= 1
            self._completed += 1
            self._condition.notify_all()

    def close(self, *, wait: bool = True, timeout: Optional[float] = None) -> bool:
        """Refuse new requests and return whether the active ones have finished."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            if wait:
                return self._condition.wait_for(lambda: not any(self._active), timeout)
            return not any(self._active)

    def try_close_idle(self) -> bool:
        """Close the pool only when no admitted or queued request can use it."""
        with self._condition:
            if any(self._active) or self._waiters:
                return False
            self._closed = True
            self._closed_reason = EVICTED_REASON
            self._condition.notify_all()
            return True

    def is_idle(self) -> bool:
        with self._condition:
            return not any(self._active) and not self._waiters

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            accepted = self._accepted
            return {
                "replicas": len(self.resources),
                "capacity": len(self.resources) * self.capacity,
                "active_requests": sum(self._active),
                "queued_requests": len(self._waiters),
                "max_queue": self.max_queue,
                "queue_timeout_seconds": self.queue_timeout,
                "accepted_requests": accepted,
                "completed_requests": self._completed,
                "rejected_requests": self._rejected,
                "timed_out_requests": self._timed_out,
                "max_active_requests": self._max_active,
                "max_queued_requests": self._max_queued,
                "mean_queue_wait_seconds": (
                    self._queue_wait_total / accepted if accepted else 0.0
                ),
                "queued_by_tenant": self._queued_by_tenant(),
                "workers": [
                    {
                        "index": index,
                        "busy": self._active[index] >= self.capacity,
                        "active_requests": self._active[index],
                        "requests": self._worker_requests[index],
                    }
                    for index in range(len(self.resources))
                ],
            }

    def _preferred_index(self, affinity_key: Optional[str]) -> Optional[int]:
        if not affinity_key:
            return None
        digest = hashlib.sha256(str(affinity_key).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % len(self.resources)

    def _select_available(self, preferred: Optional[int]) -> int:
        if preferred is not None and self._active[preferred] < self.capacity:
            return preferred
        return min(range(len(self._active)), key=self._active.__getitem__)

    def _has_capacity(self) -> bool:
        return min(self._active) < self.capacity

    def _remove_waiter(self, ticket: int) -> None:
        for waiter in self._waiters:
            if waiter.ticket == ticket:
                self._waiters.remove(waiter)
                return

    def _next_waiter_ticket(self) -> Optional[int]:
        if not self._waiters:
            return None
        if all(waiter.tenant_key is None for waiter in self._waiters):
            return self._waiters[0].ticket
        for waiter in self._waiters:
            if waiter.tenant_key != self._last_tenant:
                return waiter.ticket
        return self._waiters[0].ticket

    def _queued_by_tenant(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for waiter in self._waiters:
            tenant = waiter.tenant_key or "anonymous"
            counts[tenant] = counts.get(tenant, 0) + 1
        return counts
