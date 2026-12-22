"""One forwarded HTTP exchange that ends when either side goes away."""

from __future__ import annotations

import http.client
import select
import socket
import threading
import time
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlparse


CLIENT_GONE = "client_gone"
READ_CHUNK = 64 * 1024


class UpstreamError(OSError):
    """The host could not be reached or stopped answering."""


class UpstreamAborted(RuntimeError):
    """This side ended the exchange. ``reason`` says why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class UpstreamExchange:
    """Send a request and read its response while watching for a reason to stop.

    Blocking reads cannot notice that the client left, so a watcher thread shuts
    the upstream socket down when the client disconnects or ``should_abort``
    returns a reason. The host then sees the disconnect and can stop generating.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        client: Optional[socket.socket] = None,
        should_abort: Optional[Callable[[float], Optional[str]]] = None,
        connect_timeout: float,
        read_timeout: float,
        watch_interval: float,
    ) -> None:
        parsed = urlparse(endpoint)
        connection_class = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        self._base_path = parsed.path.rstrip("/")
        self._connection = connection_class(
            parsed.hostname or "",
            parsed.port or (443 if parsed.scheme == "https" else 80),
            timeout=connect_timeout,
        )
        self._read_timeout = read_timeout
        self._client = client
        self._should_abort = should_abort
        self._interval = watch_interval
        self._socket: Optional[socket.socket] = None
        self._response: Optional[http.client.HTTPResponse] = None
        self._closed = threading.Event()
        self._last_byte_at = time.monotonic()
        self.aborted: Optional[str] = None

    def __enter__(self) -> UpstreamExchange:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def open(
        self, method: str, path: str, *, body: Optional[bytes], headers: Mapping[str, str]
    ) -> http.client.HTTPResponse:
        try:
            self._connection.connect()
            self._socket = self._connection.sock
            self._socket.settimeout(self._read_timeout)
            if self.aborted is not None:
                raise UpstreamAborted(self.aborted)
            self._last_byte_at = time.monotonic()
            if self._client is not None or self._should_abort is not None:
                threading.Thread(
                    target=self._watch, name="machboost-upstream-watch", daemon=True
                ).start()
            self._connection.request(
                method, self._base_path + path, body=body, headers=dict(headers)
            )
            self._response = self._connection.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            raise self._failure(exc) from exc
        self._last_byte_at = time.monotonic()
        return self._response

    def read(self) -> bytes:
        """Return available bytes, or b"" when the host ends the response."""
        assert self._response is not None
        try:
            # read(n) waits to fill n bytes, delaying small events. read1
            # forwards available bytes without decoding split UTF-8.
            data = self._response.read1(READ_CHUNK)
            if not data and self._response.length:
                raise http.client.IncompleteRead(b"", self._response.length)
        except (OSError, http.client.HTTPException) as exc:
            raise self._failure(exc) from exc
        if self.aborted is not None:
            raise UpstreamAborted(self.aborted)
        self._last_byte_at = time.monotonic()
        return data

    def abort(self, reason: str) -> None:
        if self.aborted is None:
            self.aborted = reason
        if self._socket is not None:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self) -> None:
        self._closed.set()
        if self._response is not None:
            self._response.close()
        self._connection.close()

    def _failure(self, exc: BaseException) -> Exception:
        if self.aborted is not None:
            return UpstreamAborted(self.aborted)
        return UpstreamError(str(exc) or type(exc).__name__)

    def _watch(self) -> None:
        client: Any = self._client
        while not self._closed.is_set():
            if client is None:
                self._closed.wait(self._interval)
            else:
                state = _client_state(client, self._interval)
                if state is None:
                    client = None  # Unread input hides a later disconnect.
                elif not state:
                    self.abort(CLIENT_GONE)
                    return
            if self._closed.is_set() or self._should_abort is None:
                continue
            if reason := self._should_abort(time.monotonic() - self._last_byte_at):
                self.abort(reason)
                return


def _client_state(client: socket.socket, timeout: float) -> Optional[bool]:
    """Return False when the client left, None when it can no longer be watched."""
    try:
        # poll() has no limit on descriptor numbers, unlike select().
        poller = select.poll()
        poller.register(client, select.POLLIN)
        if not poller.poll(timeout * 1000):
            return True
        return None if client.recv(1, socket.MSG_PEEK) else False
    except BlockingIOError:
        return True
    except (OSError, ValueError):
        return False
