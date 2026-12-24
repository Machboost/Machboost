"""Keep slow, stalled, and departed HTTP clients from holding server capacity."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
import io
import math
import os
import resource
import select
import socket
import threading
import time
from typing import Any, Iterator, Optional, Protocol


ENVIRONMENT_PREFIX = "MACHBOOST_HTTP_"
# Files, databases, and model shards need descriptors beside client sockets.
RESERVED_FILES = 128
# A client slower than this has stopped reading, for all practical purposes.
MIN_READ_BYTES_PER_SECOND = 16 * 1024
BUSY_BODY = b'{"error":"too many connections","code":"connection_limit"}'
BUSY_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json\r\n"
    b"Retry-After: 1\r\n"
    b"Connection: close\r\n"
    b"Content-Length: %d\r\n\r\n%b" % (len(BUSY_BODY), BUSY_BODY)
)


@dataclass(frozen=True)
class HTTPLimits:
    """Each field can be set with ``MACHBOOST_HTTP_<FIELD NAME>``."""

    read_idle_seconds: float = 30.0
    read_total_seconds: float = 120.0
    write_stall_seconds: float = 60.0
    disconnect_poll_seconds: float = 0.25
    max_connections: int = 1024

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{item.name} must be positive")

    @classmethod
    def from_environment(cls) -> "HTTPLimits":
        values: dict[str, Any] = {}
        for item in fields(cls):
            raw = os.environ.get(ENVIRONMENT_PREFIX + item.name.upper())
            if raw:
                values[item.name] = type(item.default)(raw)
        return cls(**values)


def usable_connections(requested: int) -> int:
    """Raise the soft file limit if possible, then cap connections to fit it."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = requested + RESERVED_FILES
    if soft != resource.RLIM_INFINITY and soft < wanted:
        target = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            soft = target
        except (OSError, ValueError):
            pass
        return max(1, min(requested, soft - min(RESERVED_FILES, soft // 2)))
    return requested


class RequestReader(io.RawIOBase):
    """Read one request, bounded both between bytes and in total."""

    def __init__(self, connection: socket.socket, limits: HTTPLimits) -> None:
        self._connection = connection
        self._idle = limits.read_idle_seconds
        self._deadline = time.monotonic() + limits.read_total_seconds

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request was not received in time")
        self._connection.settimeout(min(self._idle, remaining))
        return self._connection.recv_into(buffer)


class ResponseWriter(io.BufferedIOBase):
    """Write a response, treating a client that stops reading as disconnected."""

    def __init__(self, connection: socket.socket, limits: HTTPLimits) -> None:
        self._connection = connection
        self._stall = limits.write_stall_seconds
        self._broken = False

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        if self._broken:
            raise ConnectionResetError("client stopped reading the response")
        view = memoryview(data).cast("B")
        sent = 0
        try:
            # Large responses get longer, but reading a byte now and then does not: the
            # request keeps its place at the model until this is written.
            deadline = time.monotonic() + self._stall + len(view) / MIN_READ_BYTES_PER_SECOND
            while sent < len(view):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self._connection.settimeout(min(self._stall, remaining))
                sent += self._connection.send(view[sent:])
        except TimeoutError as exc:
            self._broken = True
            raise ConnectionResetError("client stopped reading the response") from exc
        except OSError:
            self._broken = True
            raise
        return sent


class DisconnectWatcher(Protocol):
    def watch(self, connection: socket.socket, cancel_event: threading.Event) -> Any:
        """Set the event if the client leaves while the returned context is open."""

    def close(self) -> None: ...


class PollingDisconnectWatcher:
    """Watch every waiting request from one thread."""

    def __init__(self, limits: HTTPLimits) -> None:
        self._interval = limits.disconnect_poll_seconds
        self._watched: dict[int, tuple[socket.socket, threading.Event]] = {}
        self._lock = threading.Lock()
        self._changed = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="machboost-disconnects", daemon=True
        )
        self._thread.start()

    @contextmanager
    def watch(
        self, connection: socket.socket, cancel_event: threading.Event
    ) -> Iterator[None]:
        key = id(cancel_event)
        with self._lock:
            self._watched[key] = (connection, cancel_event)
            self._changed.set()
        try:
            yield
        finally:
            # The lock keeps the socket open for as long as the thread inspects it.
            with self._lock:
                self._watched.pop(key, None)

    def close(self) -> None:
        self._stop.set()
        self._changed.set()
        self._thread.join(timeout=self._interval * 4)

    def _run(self) -> None:
        while True:
            self._changed.wait()
            if self._stop.is_set():
                return
            with self._lock:
                if not self._watched:
                    self._changed.clear()
                for key, (connection, event) in list(self._watched.items()):
                    if has_disconnected(connection):
                        event.set()
                        del self._watched[key]
            self._stop.wait(self._interval)


def has_disconnected(connection: socket.socket) -> bool:
    try:
        poller = select.poll()
        poller.register(connection, select.POLLIN)
        if not poller.poll(0):
            return False
        return connection.recv(1, socket.MSG_PEEK) == b""
    except (BlockingIOError, InterruptedError, TimeoutError):
        return False
    except (OSError, ValueError):
        return True


class ConnectionLimiter:
    """Bound handler threads, answering the excess without starting one."""

    def __init__(self, maximum: int) -> None:
        self.maximum = int(maximum)
        self._slots = threading.BoundedSemaphore(self.maximum)

    def acquire(self, connection: socket.socket) -> bool:
        if self._slots.acquire(blocking=False):
            return True
        try:
            connection.setblocking(False)
            connection.send(BUSY_RESPONSE)
        except OSError:
            pass
        return False

    def release(self) -> None:
        self._slots.release()


def is_disconnect(error: Optional[BaseException]) -> bool:
    return isinstance(error, (ConnectionError, TimeoutError))
