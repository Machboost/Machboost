from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from machboost.http_limits import HTTPLimits
from machboost.model_trust import DownloadedModelsOnly
from machboost.providers import ProviderStore
from machboost.server import MachBoostHTTPServer, RuntimeManager
from machboost.team import TeamStore
from machboost.workspace import WorkspaceStore


ADMIN = {"Authorization": "Bearer admin-secret"}
WEBSITE = {"Origin": "https://evil.example", "Content-Type": "text/plain"}
MODEL = "mlx-community/example"
MESSAGES = [{"role": "user", "content": "hello"}]


class FakeService:
    def encode(self, text):
        return tuple(text.encode())

    def embed(self, texts):
        return [[0.0] for _ in texts]


class FakeAccelerator:
    def __init__(self) -> None:
        self.service = FakeService()
        self.tokens = 2
        self.delay = 0.0
        self.active = 0
        self.calls = []

    def generate_chat(self, messages, *, max_tokens, context=None, on_text=None, **_options):
        self.calls.append((messages, context))
        self.active += 1
        try:
            for _ in range(self.tokens):
                if on_text is not None:
                    on_text("token ")
                time.sleep(self.delay)
        finally:
            self.active -= 1
        return "token " * self.tokens, {}


class ServerCase(unittest.TestCase):
    limits = HTTPLimits(
        read_idle_seconds=0.3, write_stall_seconds=0.3, disconnect_poll_seconds=0.02
    )

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.accelerator = FakeAccelerator()
        self.loaded = []
        self.provider_models = []

    def start(self, *, team=False, limits=None, **manager_options) -> MachBoostHTTPServer:
        def load(config):
            self.loaded.append(config.model)
            return self.accelerator

        def transport(_config, _path, payload, _headers):
            self.provider_models.append(payload["model"])
            return {"choices": [{"message": {"content": "external"}, "finish_reason": "stop"}]}

        path = self.root / "team.sqlite3"
        self.server = MachBoostHTTPServer(
            ("127.0.0.1", 0),
            manager=RuntimeManager(loader=load, shutdown_timeout=0.5, **manager_options),
            workspace_store=WorkspaceStore(self.root / "workspaces"),
            team_store=TeamStore(path) if team else None,
            provider_store=ProviderStore(path, transport=transport) if team else None,
            api_token="admin-secret" if team else None,
            require_auth=team,
            limits=limits or self.limits,
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_port
        return self.server

    def request(self, path, payload=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            body = None if payload is None else json.dumps(payload)
            connection.request("GET" if body is None else "POST", path, body, headers or {})
            response = connection.getresponse()
            data = response.read()
            return response.status, json.loads(data) if data.startswith(b"{") else data
        finally:
            connection.close()

    def open_chat(self, *, stream) -> socket.socket:
        body = json.dumps({"model": MODEL, "messages": MESSAGES, "stream": stream}).encode()
        connection = socket.create_connection(("127.0.0.1", self.port))
        self.addCleanup(connection.close)
        connection.sendall(
            b"POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n%b"
            % (len(body), body)
        )
        return connection

    def wait_for(self, condition, message) -> None:
        deadline = time.monotonic() + 3
        while not condition():
            self.assertLess(time.monotonic(), deadline, message)
            time.sleep(0.01)


class BrowserAttackTests(ServerCase):
    def test_a_website_cannot_register_and_run_a_command(self) -> None:
        self.start()
        marker = self.root / "ran"
        connector = {
            "id": "x",
            "name": "x",
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-c", f"open({str(marker)!r}, 'w')"],
        }
        self.assertEqual(self.request("/api/mcp/servers", connector, WEBSITE)[0], 403)
        self.assertEqual(
            self.request("/api/mcp/servers/test", {"server_id": "x"}, WEBSITE)[0], 403
        )
        self.assertFalse(marker.exists())
        self.assertEqual(self.request("/api/extensions")[1]["mcp_servers"], [])

    def test_rebinding_and_cross_site_requests_are_refused(self) -> None:
        self.start()
        for headers in ({"Host": "evil.example"}, WEBSITE, {"Origin": "null"}):
            self.assertEqual(self.request("/api/tags", headers=headers)[0], 403)
            status, body = self.request("/api/shutdown", {}, headers)
            self.assertEqual((status, body["code"]), (403, "origin_denied"))
        self.assertEqual(self.request("/healthz")[0], 200)

    def test_local_tools_need_no_configuration(self) -> None:
        self.start()
        for headers in (
            {"Content-Type": "application/x-www-form-urlencoded"},
            {"Host": "host.docker.internal:11435"},
            {"Origin": "chrome-extension://abc"},
            {"Origin": "http://localhost:3000"},
        ):
            self.assertEqual(self.request("/api/show", {"model": MODEL}, headers)[0], 200)

    def test_a_valid_token_is_accepted_from_any_host(self) -> None:
        self.start(team=True)
        headers = {**ADMIN, "Host": "studio.example", "Origin": "https://chat.example"}
        self.assertEqual(self.request("/api/tags", headers=headers)[0], 200)


class TeamKeyTests(ServerCase):
    def key(self, *scopes, **options) -> dict[str, str]:
        payload = {"name": "key", "scopes": scopes, **options}
        status, body = self.request("/api/team/keys", payload, ADMIN)
        self.assertEqual(status, 201)
        return {"Authorization": f"Bearer {body['token']}"}

    def assertRefused(self, reason, path, payload, headers) -> None:
        status, body = self.request(path, payload, headers)
        self.assertEqual((status, body.get("code")), (403, reason), (path, payload, body))

    def test_every_inference_route_checks_scope_and_model(self) -> None:
        self.start(team=True)
        reader = self.key("models:read")
        limited = self.key("inference", allowed_models=[MODEL])
        chat = {"messages": MESSAGES, "stream": False}
        routes = [
            ("/api/chat", chat),
            ("/api/chat", {"messages": []}),
            ("/api/generate", {"prompt": "x", "stream": False}),
            ("/api/generate", {}),
            ("/api/embed", {"input": "x"}),
            ("/api/embeddings", {"prompt": "x"}),
            ("/v1/embeddings", {"input": "x"}),
            ("/v1/chat/completions", chat),
            ("/v1/completions", {"prompt": "x"}),
            ("/v1/responses", {"input": "x"}),
            ("/v1/responses/compact", {"input": [{"role": "user", "content": "x"}]}),
            ("/v1/messages", {"messages": MESSAGES, "max_tokens": 4}),
        ]
        for path, payload in routes:
            with self.subTest(path=path, payload=payload):
                self.assertRefused("scope_denied", path, {"model": MODEL, **payload}, reader)
                self.assertRefused("model_denied", path, {"model": "other", **payload}, limited)
        self.assertEqual(self.loaded, [])
        self.assertEqual(self.request("/api/chat", {"model": MODEL, **chat}, limited)[0], 200)
        self.assertEqual(
            self.request("/api/generate", {"model": MODEL}, limited)[1]["done_reason"], "load"
        )

    def test_external_requests_are_checked_limited_and_traced(self) -> None:
        self.start(team=True)
        provider = {
            "id": "p",
            "name": "p",
            "base_url": "https://provider.example",
            "models": ["paid", MODEL],
            "api_key": "fake",
        }
        self.assertEqual(self.request("/api/providers", provider, ADMIN)[0], 201)

        def ask(headers, requested=MODEL, **route):
            payload = {
                "model": requested,
                "messages": MESSAGES,
                "stream": False,
                "machboost": {"route": {"mode": "external_only", **route}},
            }
            return self.request("/v1/chat/completions", payload, headers)

        limited = self.key("inference", allowed_models=[MODEL], requests_per_minute=1)
        self.assertEqual(ask(self.key("models:read"))[0], 403)
        self.assertEqual(ask(limited, requested="paid")[0], 403)
        self.assertEqual(ask(limited, model="paid")[0], 403)
        self.assertEqual(self.provider_models, [])

        self.assertEqual(ask(limited)[0], 200)
        self.assertEqual(ask(limited)[0], 429)
        self.assertEqual(self.provider_models, [MODEL])
        traces = self.request("/api/traces", headers=ADMIN)[1]["traces"]
        self.assertEqual(
            sorted((trace["model"], trace["status"]) for trace in traces),
            [(MODEL, "completed"), (MODEL, "failed")],
        )

    def test_unloading_a_shared_model_needs_write_access(self) -> None:
        self.start(team=True)
        unload = {"model": MODEL, "messages": [], "keep_alive": 0}
        self.assertRefused("scope_denied", "/api/chat", unload, self.key("inference"))
        writer = self.key("inference", "models:write")
        self.assertEqual(self.request("/api/chat", unload, writer)[0], 200)

    def test_only_writers_can_load_a_model_that_is_not_downloaded(self) -> None:
        self.start(team=True, availability=DownloadedModelsOnly())
        chat = {"model": "someone/mlx-missing", "messages": MESSAGES, "stream": False}
        inference = self.key("inference")
        self.assertRefused("model_not_downloaded", "/api/chat", chat, inference)
        self.assertRefused(
            "model_not_downloaded", "/api/chat", {**chat, "model": str(self.root)}, inference
        )
        writer = self.key("inference", "models:write")
        self.assertEqual(self.request("/api/chat", chat, writer)[0], 200)
        # Once resident, anyone permitted to use it may do so.
        self.assertEqual(self.request("/api/chat", chat, inference)[0], 200)

    def test_requests_cannot_name_host_files_or_forge_trust(self) -> None:
        self.start(team=True)
        secret = self.root / "secret.txt"
        secret.write_text("HOST SECRET", encoding="utf-8")
        headers = self.key("inference")
        chat = {"model": MODEL, "messages": MESSAGES, "stream": False}
        forged = {"_access": {"trusts_host_paths": True}, "context_paths": [str(secret)]}
        self.assertRefused("path_denied", "/api/chat", {**chat, "options": forged}, headers)
        self.assertRefused(
            "path_denied",
            "/api/chat",
            {**chat, "messages": [{**MESSAGES[0], "images": [str(secret)]}]},
            headers,
        )
        self.assertRefused(
            "path_denied",
            "/api/generate",
            {"model": MODEL, "prompt": "x", "images": [str(secret)], "stream": False},
            headers,
        )
        self.assertEqual(
            self.request("/api/chat", {**chat, "context": str(secret)}, headers)[0], 200
        )
        self.assertNotIn("HOST SECRET", repr(self.accelerator.calls))

        self.request("/api/chat", {**chat, "options": {"context_paths": [str(secret)]}}, ADMIN)
        self.assertIn("HOST SECRET", repr(self.accelerator.calls[-1]))

    def test_connector_details_and_calls_need_permission(self) -> None:
        self.start(team=True)
        connector = {
            "id": "m",
            "name": "m",
            "transport": "stdio",
            "command": "tool",
            "args": ["--token=ARG-SECRET"],
            "env": {"KEY": "ENV-SECRET"},
        }
        self.assertEqual(self.request("/api/mcp/servers", connector, ADMIN)[0], 201)
        member = self.key("inference", "models:read")
        _, visible = self.request("/api/extensions", headers=member)
        self.assertEqual(visible["mcp_servers"][0]["name"], "m")
        self.assertEqual(visible["mcp_servers"][0]["args"], [])
        self.assertEqual(visible["gateway_tools"], [])
        self.assertNotIn("SECRET", json.dumps(visible))
        self.assertIn("ARG-SECRET", json.dumps(self.request("/api/extensions", headers=ADMIN)[1]))
        self.assertRefused("scope_denied", "/api/mcp/search", {"query": "x"}, member)
        self.assertRefused(
            "scope_denied", "/api/mcp/call", {"server_id": "m", "name": "x"}, member
        )

    def test_workspaces_can_be_limited_per_key(self) -> None:
        self.start(team=True)
        ids = []
        for name in ("one", "two"):
            (self.root / name).mkdir()
            (self.root / name / "note.md").write_text(f"{name} content", encoding="utf-8")
            body = self.request("/api/workspaces", {"path": str(self.root / name)}, ADMIN)[1]
            ids.append(body["workspace"]["id"])
        reader = self.key("inference", "workspaces:read", allowed_workspaces=[ids[0]])
        listed = self.request("/api/workspaces", headers=reader)[1]["workspaces"]
        self.assertEqual([item["id"] for item in listed], [ids[0]])
        query = {"query": "content"}
        path = "/api/workspaces/query"
        self.assertEqual(self.request(path, {"workspace_id": ids[0], **query}, reader)[0], 200)
        self.assertRefused("workspace_denied", path, {"workspace_id": ids[1], **query}, reader)

        chat = {"model": MODEL, "messages": MESSAGES, "stream": False}
        self.assertRefused("workspace_denied", "/api/chat", {**chat, "workspace_id": ids[1]}, reader)
        self.assertRefused(
            "scope_denied", "/api/chat", {**chat, "workspace_id": ids[0]}, self.key("inference")
        )

    def test_metrics_hide_other_principals(self) -> None:
        self.start(team=True)
        self.accelerator.tokens, self.accelerator.delay = 1000, 0.01
        owner, other = self.key("inference", "models:read"), self.key("inference", "models:read")
        chat = {"model": MODEL, "messages": MESSAGES, "stream": False, "request_id": "private-id"}
        thread = threading.Thread(target=self.request, args=("/api/chat", chat, owner))
        thread.start()
        self.wait_for(lambda: self.accelerator.active, "request did not start")
        _, hidden = self.request("/api/metrics", headers=other)
        _, own = self.request("/api/metrics", headers=owner)
        self.assertEqual(hidden["operations"]["active"], [])
        self.assertNotIn("team", hidden)
        self.assertNotIn("queued_by_tenant", json.dumps(hidden))
        self.assertNotIn("queued_by_tenant", json.dumps(self.request("/api/ps", headers=other)[1]))
        self.assertEqual(own["operations"]["active"][0]["request_id"], "private-id")
        self.assertEqual(self.request("/api/cancel", {"request_id": "private-id"}, owner)[0], 202)
        thread.join(3)


class RobustnessTests(ServerCase):
    def test_slow_requests_are_dropped(self) -> None:
        self.start()
        headers = socket.create_connection(("127.0.0.1", self.port))
        body = socket.create_connection(("127.0.0.1", self.port))
        self.addCleanup(headers.close)
        self.addCleanup(body.close)
        headers.sendall(b"POST /api/chat HTTP/1.1\r\n")
        body.sendall(b"POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{")
        headers.settimeout(3)
        body.settimeout(3)
        self.assertEqual(headers.recv(100), b"")
        self.assertIn(b"408", body.recv(100))

    def test_connection_limit_recovers(self) -> None:
        self.start(limits=HTTPLimits(max_connections=2, read_idle_seconds=5))
        held = [socket.create_connection(("127.0.0.1", self.port)) for _ in range(2)]
        time.sleep(0.1)
        self.assertEqual(self.request("/healthz")[0], 503)
        for connection in held:
            connection.close()
        time.sleep(0.1)
        self.assertEqual(self.request("/healthz")[0], 200)

    def test_departed_clients_release_running_and_queued_work(self) -> None:
        self.start()
        self.accelerator.tokens, self.accelerator.delay = 1000, 0.01
        running = self.open_chat(stream=False)
        self.wait_for(lambda: self.accelerator.active, "request did not start")
        queued = [self.open_chat(stream=False) for _ in range(3)]

        def waiting() -> int:
            return self.server.manager.ps()[0]["scheduler"]["queued_requests"]

        self.wait_for(lambda: waiting() == 3, "requests did not queue")
        for connection in queued:
            connection.close()
        self.wait_for(lambda: waiting() == 0, "departed clients stayed queued")
        self.assertEqual(self.accelerator.active, 1)
        running.close()
        self.wait_for(lambda: not self.accelerator.active, "generation kept running")

    def test_a_client_that_stops_reading_releases_the_model(self) -> None:
        self.start()
        self.accelerator.tokens = 200_000
        self.open_chat(stream=True)
        self.wait_for(lambda: self.accelerator.active, "request did not start")
        self.wait_for(lambda: not self.accelerator.active, "stalled client kept the model")

    def test_shutdown_does_not_wait_for_generation(self) -> None:
        self.start()
        self.accelerator.tokens, self.accelerator.delay = 1000, 0.01
        self.open_chat(stream=True)
        self.wait_for(lambda: self.accelerator.active, "request did not start")
        started = time.monotonic()
        self.assertEqual(self.request("/api/shutdown", {})[0], 200)
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())
        self.assertLess(time.monotonic() - started, 2)

    def test_invalid_input_gets_a_client_error(self) -> None:
        self.start(team=True)
        for path in ("/api/traces?limit=abc", "/api/team/clients?active_within_seconds=x"):
            self.assertEqual(self.request(path, headers=ADMIN)[0], 400)
        for messages in ("abc", [1], {"role": "user"}):
            payload = {"model": MODEL, "messages": messages}
            self.assertEqual(self.request("/api/chat", payload, ADMIN)[0], 400)



class DocumentRouteTests(ServerCase):
    def test_only_the_owner_may_have_files_read(self) -> None:
        page = self.root / "a.html"
        page.write_text("<p>private words</p>")
        server = self.start(team=True)
        key = server.team_store.create_key("Member", scopes=("inference", "models:read")).token
        payload = json.dumps({"path": str(page)})
        json_type = {"Content-Type": "application/json"}

        def ask(method: str, headers: dict[str, str]) -> tuple[int, str]:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=20)
            self.addCleanup(connection.close)
            connection.request(method, "/api/documents/read", payload if method == "POST" else None, headers)
            response = connection.getresponse()
            return response.status, response.read().decode()

        status, body = ask("POST", {**ADMIN, **json_type})
        self.assertEqual(status, 200)
        self.assertIn("private words", body)
        for method, headers, expected in (
            ("POST", json_type, 401),
            ("POST", {**json_type, "Authorization": f"Bearer {key}"}, 403),
            ("GET", ADMIN, 404),
        ):
            with self.subTest(method=method, expected=expected):
                status, body = ask(method, headers)
                self.assertEqual(status, expected, body)
                self.assertNotIn("private words", body)

    def test_a_website_cannot_have_files_read_from_a_server_without_a_key(self) -> None:
        page = self.root / "a.html"
        page.write_text("<p>private words</p>")
        self.start()
        self.assertEqual(self.request("/api/documents/read", {"path": str(page)})[0], 200)
        status, body = self.request("/api/documents/read", {"path": str(page)}, WEBSITE)
        self.assertEqual(status, 403)
        self.assertNotIn("private words", str(body))


class WebRouteTests(ServerCase):
    """Going online costs a shared Mac its address, and a link must never trigger it."""

    def test_only_the_owner_may_go_online_and_never_with_a_link(self) -> None:
        server = self.start(team=True)
        server.web = mock.Mock()
        server.web.handle.return_value = (200, {"results": []})
        key = server.team_store.create_key("Member", scopes=("inference", "models:read")).token
        for path, payload in (("/api/web/search", {"query": "x"}), ("/api/web/read", {"url": "https://a.example/"})):
            for headers, expected in (
                ({}, 401), ({"Authorization": f"Bearer {key}"}, 403), (ADMIN, 200),
            ):
                with self.subTest(path=path, expected=expected):
                    self.assertEqual(self.request(path, payload, {**headers, "Content-Type": "application/json"})[0], expected)
            self.assertEqual(self.request(f"{path}?query=x&url=https://a.example/", None, ADMIN)[0], 404)
        self.assertEqual(server.web.handle.call_count, 2)

    def test_a_website_cannot_use_it_from_a_server_without_a_key(self) -> None:
        server = self.start()
        server.web = mock.Mock()
        self.assertEqual(self.request("/api/web/search", {"query": "x"}, WEBSITE)[0], 403)
        server.web.handle.assert_not_called()


if __name__ == "__main__":
    unittest.main()
