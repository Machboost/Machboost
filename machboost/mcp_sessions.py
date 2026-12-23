"""Keep connections to MCP servers open between calls.

Many servers keep state, such as an open browser page or a signed-in session, which is
lost when every call starts a new process. Starting one also takes up to seconds.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import logging
import tempfile
import threading
import time
from typing import Any, AsyncContextManager, AsyncIterator, Callable, Coroutine, Optional, Protocol

LOGGER = logging.getLogger(__name__)
ERROR_CHARS = 400


@dataclass(frozen=True)
class SessionLimits:
    connect_seconds: float = 60.0
    call_seconds: float = 300.0
    idle_seconds: float = 300.0
    # A connection that was quiet for this long is tested before it is trusted.
    verify_after_seconds: float = 2.0
    verify_seconds: float = 10.0
    sweep_seconds: float = 5.0


class ConnectorSessions(Protocol):
    def submit(self, work: Coroutine[Any, Any, Any]) -> Any:
        """Run work that uses client() and wait for its result."""

    def client(self, server: Any) -> AsyncContextManager[Any]: ...

    def close(self) -> None: ...


Connect = Callable[[Any, Any], AsyncContextManager[Any]]


@dataclass
class _Session:
    identity: tuple[Any, ...]
    stop: asyncio.Event
    client: Any = None
    task: Optional[asyncio.Task[None]] = None
    error: Optional[BaseException] = None
    used_at: float = 0.0
    active: int = 0
    log: Any = field(default_factory=lambda: tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace"))

    last_line: str = ""

    @property
    def closed(self) -> bool:
        return self.task is None or self.task.done() or self.stop.is_set()

    def read_log(self) -> str:
        """The last line the server printed, also after its log is gone."""
        if not self.log.closed:
            self.log.seek(0)
            for line in self.log:
                self.last_line = line.strip() or self.last_line
        return self.last_line


def connection_identity(server: Any) -> tuple[Any, ...]:
    """What a connection depends on. A change to any of it needs a new one."""
    return (
        server.transport,
        server.url,
        server.command,
        tuple(server.args),
        tuple(sorted(server.env.items())),
        tuple(sorted(server.headers.items())),
    )


class PersistentSessions:
    def __init__(
        self,
        connect: Connect,
        current: Callable[[str], Any],
        *,
        limits: SessionLimits = SessionLimits(),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.connect = connect
        # Looks up a server by ID, so disabled and deleted ones are disconnected.
        self.current = current
        self.limits = limits
        self.clock = clock
        self._sessions: dict[str, _Session] = {}
        self._opening: dict[str, asyncio.Lock] = {}
        # Every connection that is not fully closed, including replaced ones.
        self._holding: set[asyncio.Task[None]] = set()
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

    def submit(self, work: Coroutine[Any, Any, Any]) -> Any:
        future = asyncio.run_coroutine_threadsafe(self._limited(work), self._running_loop())
        return future.result()

    async def _limited(self, work: Coroutine[Any, Any, Any]) -> Any:
        try:
            return await asyncio.wait_for(work, self.limits.call_seconds)
        except asyncio.TimeoutError as exc:
            raise RuntimeError(
                f"no answer within {self.limits.call_seconds:g} seconds"
            ) from exc

    def _running_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(
                    target=self._serve, args=(self._loop,), name="machboost-mcp", daemon=True
                )
                self._thread.start()
            return self._loop

    def _serve(self, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        sweeper = loop.create_task(self._sweep())
        loop.run_forever()
        sweeper.cancel()
        loop.run_until_complete(asyncio.gather(sweeper, return_exceptions=True))
        loop.close()

    @asynccontextmanager
    async def client(self, server: Any) -> AsyncIterator[Any]:
        session = await self._session(server)
        session.active += 1
        try:
            yield session.client
        except BaseException as exc:
            # A refused request leaves the connection usable; anything else may not have.
            if not _is_refusal(exc):
                self._drop(server.id, session)
                detail = self._explain(session, server)
                if detail and isinstance(exc, Exception):
                    raise RuntimeError(f"{plain_error(exc)}. It reported: {detail}") from exc
            raise
        finally:
            session.active -= 1
            session.used_at = self.clock()

    async def _session(self, server: Any) -> _Session:
        # One at a time per server, so parallel calls share one connection.
        async with self._opening.setdefault(server.id, asyncio.Lock()):
            session = self._sessions.get(server.id)
            if session is not None:
                if (
                    not session.closed
                    and session.identity == connection_identity(server)
                    and await self._alive(session)
                ):
                    return session
                self._drop(server.id, session)
            session = _Session(connection_identity(server), asyncio.Event())
            ready = asyncio.Event()
            session.task = asyncio.create_task(self._hold(server, session, ready))
            self._holding.add(session.task)
            session.task.add_done_callback(self._holding.discard)
            try:
                await asyncio.wait_for(ready.wait(), self.limits.connect_seconds)
            except asyncio.TimeoutError as exc:
                session.stop.set()
                session.task.cancel()
                raise RuntimeError(
                    f"did not start within {self.limits.connect_seconds:g} seconds"
                ) from exc
            if session.error is not None:
                detail = self._explain(session, server)
                reason = plain_error(session.error)
                raise RuntimeError(
                    f"could not connect: {reason}" + (f". It reported: {detail}" if detail else "")
                ) from session.error
            self._sessions[server.id] = session
            return session

    async def _hold(self, server: Any, session: _Session, ready: asyncio.Event) -> None:
        # Opened and closed by one task, which the SDK requires.
        try:
            async with self.connect(server, session.log) as client:
                session.client = client
                session.used_at = self.clock()
                ready.set()
                await session.stop.wait()
        except Exception as exc:
            session.error = exc
            LOGGER.debug("connector %s closed: %s", server.id, plain_error(exc))
        finally:
            session.read_log()
            session.log.close()
            ready.set()

    async def _alive(self, session: _Session) -> bool:
        if session.active or self.clock() - session.used_at < self.limits.verify_after_seconds:
            return True
        try:
            await asyncio.wait_for(
                session.client.list_tools(cache_mode="bypass"), self.limits.verify_seconds
            )
        except Exception:
            return False
        return True

    def _drop(self, server_id: str, session: _Session) -> None:
        session.stop.set()
        if self._sessions.get(server_id) is session:
            del self._sessions[server_id]

    async def _sweep(self) -> None:
        while True:
            await asyncio.sleep(self.limits.sweep_seconds)
            for server_id, session in list(self._sessions.items()):
                try:
                    server = self.current(server_id)
                except Exception:
                    # The store is closed while the server shuts down.
                    server = None
                idle = self.clock() - session.used_at > self.limits.idle_seconds
                changed = (
                    server is None
                    or not server.enabled
                    or connection_identity(server) != session.identity
                )
                if not session.active and (idle or changed or session.closed):
                    self._drop(server_id, session)

    @staticmethod
    def _explain(session: _Session, server: Any) -> str:
        """The last thing the server printed, without the secrets it was given."""
        text = session.read_log()
        for secret in (*server.env.values(), *server.headers.values()):
            if len(secret) >= 6:
                text = text.replace(secret, "[hidden]")
        return text[-ERROR_CHARS:]

    def close(self) -> None:
        with self._lock:
            loop, thread, self._loop, self._thread = self._loop, self._thread, None, None
        if loop is None or thread is None:
            return

        async def finish() -> None:
            for session in self._sessions.values():
                session.stop.set()
            self._sessions.clear()
            if self._holding:
                await asyncio.wait(set(self._holding), timeout=self.limits.verify_seconds)

        try:
            asyncio.run_coroutine_threadsafe(finish(), loop).result(self.limits.verify_seconds + 1)
        except Exception:
            LOGGER.debug("connectors did not close cleanly", exc_info=True)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(self.limits.verify_seconds)


def _is_refusal(error: BaseException) -> bool:
    from mcp.shared.exceptions import MCPError
    from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT

    return isinstance(error, MCPError) and error.error.code not in (
        CONNECTION_CLOSED, REQUEST_TIMEOUT,
    )


def plain_error(error: BaseException) -> str:
    """Find the message worth reading inside the groups that async code raises."""
    while inner := getattr(error, "exceptions", ()):
        error = inner[0]
    return str(error) or type(error).__name__
