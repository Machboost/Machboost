"""Serve several MachBoost hosts behind one endpoint.

A server started with ``--pool`` hands each inference request to ``PoolGateway``.
The gateway asks a ``HostRouter`` for a host, then either runs the request on the
local engine or forwards it to a peer. Nothing reaches the client until a host
produces answer text, so an earlier failure can move to another host unseen.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence
from urllib.parse import quote
import uuid

from .access import require_inference
from .claude_desktop import resolve_claude_desktop_model
from .client import MachBoostAPIError, MachBoostClient
from .connections import ConnectionStore
from .models import catalog_rows
from .pool_settings import PoolSettings
from .request_inputs import IMAGE_PART_TYPES, PATH_OPTIONS
from .routing import (
    HostLease,
    HostSnapshot,
    HostTarget,
    Outcome,
    RouteRequest,
    ScoredHostRouter,
    classify_response,
    conversation_affinity,
    probe_host,
)
from .scheduler import RequestAdmissionError
from .server import RequestCancelled, ollama_model_rows
from .streams import StreamGuard, stream_protocol
from .team import TeamAccessError
from .upstream import CLIENT_GONE, UpstreamAborted, UpstreamError, UpstreamExchange, client_state


# Options that make a host load a model other than the one the request is for.
MODEL_OPTIONS = ("draft_model",)
# A longer text is content, not the name of a file.
MAX_PATH_CHARS = 1_024
FORWARDED_HEADER = "X-MachBoost-Forwarded"
HOST_HEADER = "X-MachBoost-Host"
LOCAL_HOST_ID = "local"
CANCELLED = "cancelled"
HOST_UNRESPONSIVE = "host_unresponsive"
STATUS_PATH = "/api/pool/status"
# Everything else, including the client's own credentials, stays here.
FORWARDED_REQUEST_HEADERS = ("Accept", "anthropic-version", "anthropic-beta")
FORWARDED_RESPONSE_HEADERS = ("Content-Type", "Cache-Control")


@dataclass(frozen=True)
class InferenceRoute:
    handler: str
    request_prefix: str
    applies_skills: bool = True
    # Where the instructions saved on this Mac go when a peer runs the request.
    instructions: str = "messages"


ROUTES = {
    "/api/chat": InferenceRoute("handle_ollama_chat", "chat"),
    "/api/generate": InferenceRoute("handle_ollama_generate", "generate", False),
    "/v1/chat/completions": InferenceRoute("handle_openai_chat", "chatcmpl"),
    "/v1/completions": InferenceRoute("handle_openai_completion", "cmpl", False),
    "/v1/responses": InferenceRoute("handle_openai_response", "resp", instructions="instructions"),
    "/v1/messages": InferenceRoute("handle_anthropic_message", "msg", instructions="system"),
}


def _option(payload: dict[str, Any], *names: str) -> Iterator[Any]:
    """The values a request gives for an option, in any of the places that allow it."""
    extension = payload.get("machboost")
    extension = extension if isinstance(extension, dict) else {}
    for place in (payload, payload.get("options"), extension, extension.get("options")):
        if isinstance(place, dict):
            yield from (place[name] for name in names if place.get(name))


def names_local_files(payload: dict[str, Any]) -> bool:
    """Whether a request names a file on this Mac, which a peer could not open."""
    return any(_is_file(value) for value in _option(payload, *PATH_OPTIONS)) or any(
        _is_file(value)
        for name in ("images", "messages", "input", "prompt")
        for value in _images(payload.get(name), named=name == "images")
    )


def _is_file(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return any(map(_is_file, value))
    if not isinstance(value, str) or len(value) > MAX_PATH_CHARS:
        return False
    try:
        return Path(value.removeprefix("file://")).expanduser().exists()
    except (OSError, RuntimeError, ValueError):
        return False


def _images(value: Any, *, named: bool = False) -> Iterator[Any]:
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _images(item, named=named)
    elif isinstance(value, dict):
        kind = str(value.get("type") or "")
        for name in ("images", "image_url", "image", "url", "path", "data"):
            if name == "images" or named or kind in IMAGE_PART_TYPES:
                yield from _images(value.get(name), named=True)
        yield from _images(value.get("content"))
    elif named and value:
        yield value


def names_server_inputs(payload: dict[str, Any]) -> bool:
    """Whether a request carries context or images that could name a file or URL."""
    if any(_option(payload, *PATH_OPTIONS)):
        return True
    return bool(payload.get("images")) or any(
        _has_image(payload.get(name)) for name in ("messages", "input", "prompt")
    )


def _has_image(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return any(_has_image(item) for item in value)
    if not isinstance(value, dict):
        return False
    return (
        bool(value.get("images"))
        or str(value.get("type") or "") in IMAGE_PART_TYPES
        or _has_image(value.get("content"))
    )


class HostSource(ABC):
    @abstractmethod
    def targets(self) -> Sequence[HostTarget]:
        """Return the current peers. Called about once a second."""


class StaticHostSource(HostSource):
    def __init__(self, targets: Iterable[HostTarget]) -> None:
        self._targets = tuple(targets)

    def targets(self) -> Sequence[HostTarget]:
        return self._targets


class ConnectionHostSource(HostSource):
    """Use the devices saved by ``machboost connect``, following later changes."""

    def __init__(self, store: Optional[ConnectionStore] = None) -> None:
        self._store = store or ConnectionStore()
        self._version: Optional[tuple[int, int]] = None
        self._targets: tuple[HostTarget, ...] = ()

    def targets(self) -> Sequence[HostTarget]:
        try:
            metadata = self._store.path.stat()
            version = (metadata.st_mtime_ns, metadata.st_ino)
        except OSError:
            version = (0, 0)
        if version != self._version:
            try:
                self._targets = tuple(
                    HostTarget(
                        profile.id, profile.name, profile.endpoint, self._store.token(profile)
                    )
                    for profile in self._store.list()
                )
            except ValueError:
                return self._targets  # Keep serving with the last readable list.
            self._version = version
        return self._targets


class LocalEngine(ABC):
    """This Mac as one member of the pool, called without HTTP."""

    @abstractmethod
    def snapshot(self) -> HostSnapshot: ...

    @abstractmethod
    def serve(self, handler: Any, route: InferenceRoute, payload: dict[str, Any]) -> None: ...


class ServerEngine(LocalEngine):
    def __init__(self, server: Any) -> None:
        self._server = server

    def snapshot(self) -> HostSnapshot:
        started = time.monotonic()
        return HostSnapshot(
            online=True,
            started_at=started,
            metrics=self._server.manager.metrics(),
            catalog=tuple(catalog_rows()),
        )

    def serve(self, handler: Any, route: InferenceRoute, payload: dict[str, Any]) -> None:
        getattr(handler, route.handler)(payload)


class HostMonitor:
    """Refresh host state in the background so requests never wait for a check."""

    def __init__(
        self,
        router: ScoredHostRouter,
        source: HostSource,
        local: LocalEngine,
        settings: PoolSettings,
        *,
        local_name: str,
        client_factory: Callable[..., MachBoostClient] = MachBoostClient,
    ) -> None:
        self._router = router
        self._source = source
        self._local = local
        self._settings = settings
        self._local_target = HostTarget(LOCAL_HOST_ID, local_name, "")
        self._client_factory = client_factory
        self._stop = threading.Event()
        self._watched: dict[str, HostTarget] = {}
        self._first_checks: list[threading.Event] = []

    def start(self) -> None:
        self._sync_targets()
        threading.Thread(target=self._supervise, name="machboost-pool", daemon=True).start()
        deadline = time.monotonic() + 2 * self._settings.probe_timeout
        for checked in list(self._first_checks):
            checked.wait(max(0.0, deadline - time.monotonic()))

    def stop(self) -> None:
        self._stop.set()

    def _supervise(self) -> None:
        while not self._stop.wait(self._settings.probe_interval):
            self._sync_targets()

    def _sync_targets(self) -> None:
        current = {
            target.id: target for target in (self._local_target, *self._source.targets())
        }
        if current == self._watched:
            return
        added = [
            target for key, target in current.items() if self._watched.get(key) != target
        ]
        self._watched = current
        self._router.set_targets(tuple(current.values()))
        for target in added:
            checked = threading.Event()
            self._first_checks.append(checked)
            threading.Thread(
                target=self._check_forever,
                args=(target, checked),
                name=f"machboost-pool-{target.name}",
                daemon=True,
            ).start()

    def _check_forever(self, target: HostTarget, checked: threading.Event) -> None:
        client = None
        if target.id != LOCAL_HOST_ID:
            client = self._client_factory(
                target.endpoint,
                timeout=self._settings.probe_timeout,
                api_token=target.api_token or "",
            )
        catalog: Optional[tuple[dict[str, Any], ...]] = None
        catalog_at = 0.0
        while not self._stop.is_set() and self._watched.get(target.id) == target:
            try:
                if client is None:
                    snapshot = self._local.snapshot()
                else:
                    if time.monotonic() - catalog_at >= self._settings.catalog_interval:
                        catalog = None
                    snapshot = probe_host(client, catalog=catalog)
                    if not snapshot.online:
                        catalog = None
                    elif catalog is None and not snapshot.stale:
                        catalog, catalog_at = snapshot.catalog, time.monotonic()
                self._router.observe(target.id, snapshot)
            except Exception:
                pass  # A check that cannot run leaves the previous state in place.
            checked.set()
            self._stop.wait(self._settings.probe_interval)


@dataclass
class _InFlight:
    request_id: str
    principal_id: str
    model: str
    cancelled: bool = False
    # The client closed its connection while it waited for a host.
    left: bool = False
    target: Optional[HostTarget] = None
    exchange: Optional[UpstreamExchange] = None


@dataclass
class _Attempt:
    """What one host did. ``replay`` shows its failure to the client."""

    outcome: Outcome
    delivered: bool = False
    replay: Optional[Callable[[], None]] = None
    # The host explained the failure, rather than just going away.
    explained: bool = False


@dataclass
class _Timing:
    started_at: float = field(default_factory=time.time)
    first_output_at: Optional[float] = None


class PoolGateway:
    def __init__(
        self,
        source: HostSource,
        *,
        settings: Optional[PoolSettings] = None,
        router: Optional[ScoredHostRouter] = None,
        local_name: str = "This Mac",
        client_factory: Callable[..., MachBoostClient] = MachBoostClient,
    ) -> None:
        self.settings = settings or PoolSettings.from_env()
        self.router = router or ScoredHostRouter(settings=self.settings)
        self._source = source
        self._local_name = local_name
        self._client_factory = client_factory
        self._local: Optional[LocalEngine] = None
        self._monitor: Optional[HostMonitor] = None
        self._lock = threading.Lock()
        self._in_flight: dict[str, _InFlight] = {}
        self._counters: Counter[str] = Counter()
        self._kept_local: Counter[str] = Counter()

    def attach(self, server: Any) -> None:
        """Join a server as its local engine and begin watching peers."""
        self._local = ServerEngine(server)
        self._monitor = HostMonitor(
            self.router,
            self._source,
            self._local,
            self.settings,
            local_name=self._local_name,
            client_factory=self._client_factory,
        )
        self._monitor.start()

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()

    # Server hooks

    def handle_post(self, handler: Any, path: str, payload: dict[str, Any]) -> bool:
        """Serve a request. False leaves it to the server's normal handling."""
        if handler.headers.get(FORWARDED_HEADER):
            return False
        if path == "/api/cancel":
            return self._cancel(handler, payload)
        route = ROUTES.get(path)
        if route is None:
            return False
        if reason := self._local_only_reason(handler, route, payload):
            with self._lock:
                self._kept_local[reason] += 1
            return False
        require_inference(handler.principal, str(payload["model"]))
        return self._serve(handler, path, route, payload)

    def handle_get(self, handler: Any, path: str) -> bool:
        if path != STATUS_PATH:
            return False
        if handler.principal.kind != "admin" and not handler.principal.permits("team:admin"):
            handler.send_error_json(
                403, "pool status requires an administrator", code="scope_denied"
            )
            return True
        handler.send_json(self.status())
        return True

    def merge_model_rows(self, local: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Add models that only peers have to a local Ollama-style listing."""
        rows = {str(row["name"]): row for row in local}
        for target, snapshot in self.router.snapshots():
            if target.id == LOCAL_HOST_ID or snapshot is None or not snapshot.online:
                continue
            ready = [
                row
                for row in snapshot.catalog
                if str(row.get("support") or "ready") == "ready"
            ]
            for row in ollama_model_rows(ready, (), ()):
                rows.setdefault(str(row["name"]), row)
        return [rows[name] for name in sorted(rows, key=str.lower)]

    def status(self) -> dict[str, Any]:
        with self._lock:
            in_flight = Counter(
                item.target.id for item in self._in_flight.values() if item.target is not None
            )
            counters = dict(self._counters)
            kept_local = dict(self._kept_local)
        hosts = self.router.host_status(RouteRequest(model=None))
        for host in hosts:
            host["in_flight"] = in_flight.get(host["id"], 0)
        return {
            "schema": "machboost.pool.v1",
            "hosts": hosts,
            "requests": {
                key: counters.get(key, 0)
                for key in ("served", "failovers", "interrupted", "failed", "client_left")
            },
            "kept_local": kept_local,
        }

    # Routing

    def _local_only_reason(
        self, handler: Any, route: InferenceRoute, payload: dict[str, Any]
    ) -> Optional[str]:
        """Name the state on this Mac that a request depends on, if any."""
        extension = payload.get("machboost")
        extension = extension if isinstance(extension, dict) else {}
        provider = extension.get("route") or {}
        mode = provider.get("mode") if isinstance(provider, dict) else provider
        if str(mode or "local_only").strip().lower() != "local_only":
            return "external_provider"
        if payload.get("workspace_id") or extension.get("workspace_id"):
            return "workspace"
        # Peers see the gateway's own key, which may be trusted to open files and
        # private URLs. This Mac's checks must decide what a team key can name.
        if handler.principal.kind != "admin" and names_server_inputs(payload):
            return "restricted_input"
        # For the same reason, only this Mac knows that the key may not fetch models.
        if any(_option(payload, *MODEL_OPTIONS)) and not handler.principal.permits("models:write"):
            return "restricted_input"
        if names_local_files(payload):
            return "local_file"
        model = str(payload.get("model") or "").strip()
        if not model or not (payload.get("messages") or payload.get("prompt") or payload.get("input")):
            return "no_prompt"  # Ollama uses these to load and unload models.
        if handler.models.resolve(model)[1] is not None:
            return "model_alias"
        return None

    def _serve(
        self, handler: Any, path: str, route: InferenceRoute, payload: dict[str, Any]
    ) -> bool:
        payload = dict(payload)
        if path == "/v1/messages":
            payload["model"] = resolve_claude_desktop_model(
                str(payload["model"]), handler.claude_gateway_model_names
            )
        request = _route_request(payload)
        instructions = (
            _instructions(handler.extensions, payload) if route.applies_skills else None
        )
        lease = self.router.select(request)
        full = lease is None and self.router.wait_for_room(request, 0.0)
        if lease is None and not full:
            if known := self._known_offline(request):
                handler.send_error_json(
                    503,
                    f"no online host has {request.model} ready; {known} is unavailable",
                    code="no_host",
                )
                return True
            return False
        try:
            entry = self._register(handler, route, payload)
        except Exception:
            if lease is not None:
                self.router.release(lease)
            raise
        attempted: list[str] = []
        suspects: list[HostLease] = []
        failure: Optional[_Attempt] = None
        give_up_at = time.monotonic() + self.settings.busy_wait
        try:
            while lease is not None or (
                lease := self._wait_for_host(handler, request, entry, attempted, give_up_at)
            ):
                attempted.append(lease.target.id)
                entry.target = lease.target
                try:
                    if lease.target.id == LOCAL_HOST_ID:
                        attempt = self._run_local(handler, route, path, payload)
                    else:
                        attempt = self._run_remote(
                            handler, path, _with_instructions(payload, route, instructions),
                            lease, entry,
                        )
                finally:
                    self.router.release(lease)
                self.router.report(lease, attempt.outcome)
                if attempt.outcome is Outcome.SUSPECT:
                    suspects.append(lease)
                if attempt.outcome is Outcome.SUCCESS:
                    # The same request worked here, so the earlier host was at fault.
                    for suspect in suspects:
                        self.router.report(suspect, Outcome.HOST_FAILED)
                if attempt.delivered:
                    return True
                if failure is None or attempt.explained or not failure.explained:
                    failure = attempt
                if not attempt.outcome.retry_elsewhere or entry.cancelled:
                    break
                if attempt.outcome is Outcome.BUSY:
                    attempted.remove(lease.target.id)  # It may have room in a moment.
                lease = self.router.select(request, exclude=attempted)
                if lease is not None and attempt.outcome is not Outcome.BUSY:
                    self._count("failovers")
            if entry.left:
                return True
            if entry.cancelled and (failure is None or failure.outcome is Outcome.BUSY):
                failure = _refusal(handler, 409, "request cancelled", "request_cancelled")
            if failure is None:
                failure = _refusal(handler, 429, "every host is full", "queue_timeout")
            assert failure.replay is not None
            self._count("failed")
            failure.replay()
            return True
        finally:
            with self._lock:
                self._in_flight.pop(entry.request_id, None)

    def _wait_for_host(
        self,
        handler: Any,
        request: RouteRequest,
        entry: _InFlight,
        attempted: Sequence[str],
        give_up_at: float,
    ) -> Optional[HostLease]:
        """Hold a request while every host is full, and hand it to the first with room."""
        entry.target = entry.exchange = None
        while not entry.cancelled and (remaining := give_up_at - time.monotonic()) > 0:
            pause = min(remaining, self.settings.watch_interval)
            if not self.router.wait_for_room(request, pause, exclude=attempted):
                return self.router.select(request, exclude=attempted)
            if client_state(handler.connection, 0.0) is False:
                self._count("client_left")
                entry.left = True
                return None
            if lease := self.router.select(request, exclude=attempted):
                return lease
        return None

    def _register(
        self, handler: Any, route: InferenceRoute, payload: dict[str, Any]
    ) -> _InFlight:
        # Naming the request here lets this gateway cancel it on whichever host
        # ends up running it.
        request_id = str(payload.get("request_id") or "").strip()
        if not request_id:
            request_id = f"{route.request_prefix}-{uuid.uuid4().hex}"
            payload["request_id"] = request_id
        entry = _InFlight(request_id, handler.principal.id, str(payload["model"]))
        with self._lock:
            if request_id in self._in_flight:
                raise ValueError(f"request_id is already active: {request_id}")
            self._in_flight[request_id] = entry
        return entry

    def _known_offline(self, request: RouteRequest) -> Optional[str]:
        """Name a host that has the model but cannot serve it now."""
        names = []
        for target, snapshot in self.router.snapshots():
            if target.id == LOCAL_HOST_ID or snapshot is None or snapshot.online:
                continue
            for row in snapshot.catalog:
                if row.get("cached") and request.model in (row.get("name"), row.get("repository")):
                    names.append(target.name)
        return ", ".join(dict.fromkeys(names)) or None

    # Local execution

    def _run_local(
        self, handler: Any, route: InferenceRoute, path: str, payload: dict[str, Any]
    ) -> _Attempt:
        assert self._local is not None
        connection = handler.wfile
        held = _HeldResponse(connection, path)
        handler.wfile = held
        error: Optional[Exception] = None
        try:
            self._local.serve(handler, route, dict(payload))
        except (BrokenPipeError, ConnectionResetError):
            self._count("client_left")
            return _Attempt(Outcome.REQUEST_FAILED, delivered=True)
        except Exception as exc:
            error = exc
        finally:
            handler.wfile = connection
        if error is None and (held.sent or not held.failed):
            held.commit()
            self._count("served")
            return _Attempt(Outcome.SUCCESS, delivered=True)
        if held.sent:
            raise error  # type: ignore[misc]  # Too late to choose another host.
        # Forget the discarded headers so a later response can be written.
        handler.__dict__.pop("_headers_buffer", None)
        if error is None:
            return _Attempt(Outcome.SUSPECT, replay=held.commit, explained=True)

        def raise_error() -> None:
            raise error  # type: ignore[misc]

        return _Attempt(_classify_local(error), replay=raise_error, explained=True)

    # Forwarding

    def _run_remote(
        self,
        handler: Any,
        path: str,
        payload: dict[str, Any],
        lease: HostLease,
        entry: _InFlight,
    ) -> _Attempt:
        timing = _Timing()
        status = "failed"
        try:
            # Peers see one gateway key, so per-person limits apply here.
            with handler.server.team_admission.slot(handler.principal, entry.model):
                attempt = self._forward(handler, path, payload, lease, entry, timing)
            if attempt.outcome is Outcome.SUCCESS:
                status = "completed"
            elif entry.cancelled:
                status = "cancelled"
            return attempt
        finally:
            if handler.teams is not None:
                handler.teams.record_trace(
                    request_id=entry.request_id,
                    principal=handler.principal,
                    endpoint=path,
                    model=entry.model,
                    status=status,
                    started_at=timing.started_at,
                    finished_at=time.time(),
                    time_to_first_token_s=(
                        timing.first_output_at - timing.started_at
                        if timing.first_output_at is not None
                        else None
                    ),
                    metadata={"pool_host": lease.target.name},
                )

    def _forward(
        self,
        handler: Any,
        path: str,
        payload: dict[str, Any],
        lease: HostLease,
        entry: _InFlight,
        timing: _Timing,
    ) -> _Attempt:
        target = lease.target
        exchange = UpstreamExchange(
            target.endpoint,
            client=handler.connection,
            should_abort=lambda idle: self._abort_reason(target, idle),
            connect_timeout=self.settings.connect_timeout,
            read_timeout=self.settings.read_timeout,
            watch_interval=self.settings.watch_interval,
        )
        entry.exchange = exchange
        guard: Optional[StreamGuard] = None
        content_type = ""
        try:
            with exchange:
                response = exchange.open(
                    "POST",
                    path,
                    body=json.dumps(_forwarded_payload(payload)).encode("utf-8"),
                    headers=_forwarded_headers(handler, target),
                )
                content_type = response.getheader("Content-Type") or ""
                protocol = stream_protocol(path, content_type)
                if response.status != 200 or protocol is None:
                    body = bytearray()
                    while chunk := exchange.read():
                        body += chunk
                    return self._finish_body(
                        handler, target, entry, response.status, response, bytes(body)
                    )
                guard = StreamGuard(protocol, hold_preamble=True)
                sent = False
                while chunk := exchange.read():
                    if ready := guard.feed(chunk):
                        if not sent:
                            sent = True
                            timing.first_output_at = time.time()
                            _start_response(handler, 200, response, target)
                        _write(handler, ready)
                if not guard.finished:
                    raise UpstreamError("the connection closed before the answer finished")
                if not guard.failed:
                    self._count("served")
                    return _Attempt(Outcome.SUCCESS, delivered=True)
                if sent:
                    # The host's own error is already in the stream.
                    self._count("interrupted")
                    return _Attempt(Outcome.REQUEST_FAILED, delivered=True)
                held = guard.release()

                def replay_stream() -> None:
                    _start_response(handler, 200, response, target)
                    _write(handler, held)

                return _Attempt(Outcome.SUSPECT, replay=replay_stream, explained=True)
        except _ClientLeft:
            self._abandon(target, entry)
            return _Attempt(Outcome.REQUEST_FAILED, delivered=True)
        except UpstreamAborted as exc:
            self._cancel_remote(target, entry.request_id)
            if exc.reason == CLIENT_GONE:
                self._count("client_left")
                return _Attempt(Outcome.REQUEST_FAILED, delivered=True)
            if exc.reason == CANCELLED:
                return self._interrupted(
                    handler, guard, Outcome.REQUEST_FAILED, 409, "request cancelled",
                    "request_cancelled",
                )
            return self._interrupted(
                handler, guard, Outcome.HOST_FAILED, 502,
                f"{target.name} stopped responding", "upstream_unavailable",
            )
        except UpstreamError as exc:
            return self._interrupted(
                handler, guard, Outcome.HOST_FAILED, 502,
                f"{target.name} failed: {exc}", "upstream_unavailable",
            )

    def _finish_body(
        self,
        handler: Any,
        target: HostTarget,
        entry: _InFlight,
        status: int,
        response: Any,
        body: bytes,
    ) -> _Attempt:
        if status == 200:
            _start_response(handler, 200, response, target, length=len(body))
            _write(handler, body)
            self._count("served")
            return _Attempt(Outcome.SUCCESS, delivered=True)
        try:
            detail = json.loads(body)
        except ValueError:
            detail = {}
        detail = detail if isinstance(detail, dict) else {}
        outcome = classify_response(status, str(detail.get("code") or "") or None)
        if entry.cancelled:
            outcome = Outcome.REQUEST_FAILED

        def replay() -> None:
            if status in {401, 403}:
                # The client's own key is fine. The gateway's saved key is not.
                handler.send_error_json(
                    502,
                    f"{target.name} refused the gateway's saved key: "
                    f"{detail.get('error') or status}",
                    code="upstream_denied",
                )
                return
            _start_response(handler, status, response, target, length=len(body))
            _write(handler, body)

        return _Attempt(outcome, replay=replay, explained=True)

    def _interrupted(
        self,
        handler: Any,
        guard: Optional[StreamGuard],
        outcome: Outcome,
        status: int,
        message: str,
        code: str,
    ) -> _Attempt:
        if guard is None or not guard.content_started:
            return _Attempt(
                outcome, replay=lambda: handler.send_error_json(status, message, code=code)
            )
        self._count("interrupted")
        try:
            _write(handler, guard.interrupted(message))
        except _ClientLeft:
            pass
        return _Attempt(outcome, delivered=True)

    def _abort_reason(self, target: HostTarget, idle_seconds: float) -> Optional[str]:
        # A long prefill is silent too, so also require failed health checks.
        limit = self.settings.hang_timeout
        if idle_seconds >= limit and self.router.silent_seconds(target.id) >= limit:
            return HOST_UNRESPONSIVE
        return None

    # Cancellation

    def _cancel(self, handler: Any, payload: dict[str, Any]) -> bool:
        request_id = str(payload.get("request_id") or "").strip()
        with self._lock:
            entry = self._in_flight.get(request_id)
        if entry is None or (
            handler.principal.kind != "admin" and handler.principal.id != entry.principal_id
        ):
            return False
        entry.cancelled = True
        target, exchange = entry.target, entry.exchange
        if target is not None and target.id == LOCAL_HOST_ID:
            return False
        # Without a target it still waits for a host, and stops as soon as it looks up.
        if target is not None and not self._send_cancel(target, request_id) and exchange is not None:
            exchange.abort(CANCELLED)
        handler.send_json(
            {"status": "cancelling", "request_id": request_id, "cancelled": True}, status=202
        )
        return True

    def _abandon(self, target: HostTarget, entry: _InFlight) -> None:
        self._count("client_left")
        self._cancel_remote(target, entry.request_id)

    def _cancel_remote(self, target: HostTarget, request_id: str) -> None:
        # A host may not notice the closed connection until it writes again.
        threading.Thread(
            target=self._send_cancel, args=(target, request_id), daemon=True
        ).start()

    def _send_cancel(self, target: HostTarget, request_id: str) -> bool:
        client = self._client_factory(
            target.endpoint,
            timeout=self.settings.cancel_timeout,
            api_token=target.api_token or "",
        )
        try:
            return client.cancel(request_id)
        except MachBoostAPIError:
            return False

    def _count(self, name: str) -> None:
        with self._lock:
            self._counters[name] += 1


class _HeldResponse:
    """Stand in for the client socket until the local engine produces an answer."""

    def __init__(self, connection: Any, path: str) -> None:
        self._connection = connection
        self._path = path
        self._head = bytearray()
        self._guard: Optional[StreamGuard] = None
        self.sent = False

    @property
    def failed(self) -> bool:
        return self._guard is not None and self._guard.failed

    @property
    def closed(self) -> bool:
        return self._connection.closed

    def write(self, data: bytes) -> int:
        if self.sent:
            return self._connection.write(data)
        if self._guard is not None:
            self._send(self._guard.feed(bytes(data)))
            return len(data)
        self._head += data
        end = self._head.find(b"\r\n\r\n")
        if end < 0:
            return len(data)
        head, body = bytes(self._head[: end + 4]), bytes(self._head[end + 4 :])
        protocol = stream_protocol(self._path, _header(head, b"content-type"))
        if protocol is None:
            self._head.clear()
            self._send(head + body)
            return len(data)
        self._head = bytearray(head)
        self._guard = StreamGuard(protocol, hold_preamble=True)
        self._send(self._guard.feed(body))
        return len(data)

    def flush(self) -> None:
        if self.sent:
            self._connection.flush()

    def commit(self) -> None:
        """Send whatever is still held back."""
        if not self.sent:
            self._send(self._guard.release() if self._guard is not None else b"", force=True)
        self._connection.flush()

    def _send(self, data: bytes, *, force: bool = False) -> None:
        if not data and not force:
            return
        self.sent = True
        self._connection.write(bytes(self._head) + data)
        self._head.clear()


class _ClientLeft(BrokenPipeError):
    """The client closed its connection while being written to."""


def _header(head: bytes, name: bytes) -> str:
    for line in head.split(b"\r\n")[1:]:
        key, _, value = line.partition(b":")
        if key.strip().lower() == name:
            return value.strip().decode("latin-1")
    return ""


def _write(handler: Any, data: bytes) -> None:
    try:
        handler.wfile.write(data)
        handler.wfile.flush()
    except OSError as exc:
        raise _ClientLeft from exc


def _start_response(
    handler: Any,
    status: int,
    response: Any,
    target: HostTarget,
    *,
    length: Optional[int] = None,
) -> None:
    try:
        handler.send_response(status)
        for name in FORWARDED_RESPONSE_HEADERS:
            if value := response.getheader(name):
                handler.send_header(name, " ".join(value.split()))
        if length is not None:
            handler.send_header("Content-Length", str(length))
        handler.send_header(HOST_HEADER, quote(target.name))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True
    except OSError as exc:
        raise _ClientLeft from exc


def _forwarded_headers(handler: Any, target: HostTarget) -> dict[str, str]:
    headers = {"Content-Type": "application/json", FORWARDED_HEADER: "1"}
    for name in FORWARDED_REQUEST_HEADERS:
        if value := handler.headers.get(name):
            headers[name] = value
    if target.api_token:
        headers["Authorization"] = f"Bearer {target.api_token}"
    return headers


def _forwarded_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # Instructions saved on a peer belong to that peer's own users.
    extension = payload.get("machboost")
    extension = dict(extension) if isinstance(extension, dict) else {}
    extension["skills"] = "off"
    return {**payload, "machboost": extension}


def _refusal(handler: Any, status: int, message: str, code: str) -> _Attempt:
    return _Attempt(
        Outcome.BUSY, replay=lambda: handler.send_error_json(status, message, code=code)
    )


def _instructions(extensions: Any, payload: dict[str, Any]) -> Optional[str]:
    """The instructions saved on this Mac that a request asks for, if any."""
    extension = payload.get("machboost")
    requested = extension.get("skills") if isinstance(extension, dict) else None
    if requested in (False, "off"):
        return None
    if requested in (None, "enabled"):
        return extensions.skill_prompt(None)
    return extensions.skill_prompt(
        [requested] if isinstance(requested, str) else [str(item) for item in requested]
    )


def _with_instructions(
    payload: dict[str, Any], route: InferenceRoute, instructions: Optional[str]
) -> dict[str, Any]:
    """Put them first, where this Mac would have put them."""
    if not instructions:
        return payload
    given = payload.get(route.instructions)
    if route.instructions == "messages":
        return {**payload, "messages": [{"role": "system", "content": instructions}, *(given or ())]}
    if isinstance(given, list):
        return {**payload, route.instructions: [{"type": "text", "text": instructions}, *given]}
    return {**payload, route.instructions: f"{instructions}\n\n{given}" if given else instructions}


def _classify_local(error: Exception) -> Outcome:
    if isinstance(error, RequestAdmissionError):
        if error.reason == "request_cancelled":
            return Outcome.REQUEST_FAILED
        return Outcome.BUSY
    # These are this gateway's own limits, which other hosts must not bypass.
    if isinstance(error, (RequestCancelled, TeamAccessError)):
        return Outcome.REQUEST_FAILED
    if isinstance(error, (ImportError, MemoryError, OSError, RuntimeError)):
        return Outcome.HOST_FAILED
    return Outcome.REQUEST_FAILED


def _route_request(payload: dict[str, Any]) -> RouteRequest:
    model = str(payload["model"]).strip()
    messages = payload.get("messages") or payload.get("input") or ()
    if not isinstance(messages, list):
        messages = ()
    system = payload.get("system") or payload.get("instructions")
    lookup, remember = conversation_affinity(model, system, messages)
    options = [
        value
        for value in (payload, payload.get("options"), payload.get("machboost_options"))
        if isinstance(value, dict)
    ]
    explicit = next((item["affinity_key"] for item in options if item.get("affinity_key")), None)
    if explicit is not None:
        lookup = remember = (f"client:{model}:{explicit}",)
    limits = (
        item.get(name)
        for item in options
        for name in ("num_predict", "max_tokens", "max_completion_tokens", "max_output_tokens")
    )
    max_tokens = next(
        (int(value) for value in limits if isinstance(value, (int, float)) and value > 0), None
    )
    prompt = messages or payload.get("prompt") or payload.get("input") or ""
    return RouteRequest(
        model=model,
        max_tokens=max_tokens,
        prompt_characters=len(str(prompt)) + len(str(system or "")),
        affinity_keys=lookup,
        remember_keys=remember,
    )
