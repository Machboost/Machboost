"""The pooling gateway against real server processes that run a fake model."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

from machboost.connections import ConnectionStore
from machboost.models import resolve_model
from machboost.pool import (
    ConnectionHostSource,
    PoolGateway,
    StaticHostSource,
    names_local_files,
)
from machboost.team import TeamAccessError
from tests.pool_cluster import MODEL, PEER_TOKEN, Cluster, Host, answer, wait_until


class PoolRoutingTests(unittest.TestCase):
    def test_alias_requests_go_to_the_host_that_has_the_model_resident(self):
        with Cluster(Host("cold", loaded=False), Host("warm")) as cluster:
            hosts = [cluster.chat(str(index)).host for index in range(4)]
            by_repository = cluster.chat("x", model=resolve_model(MODEL).model).host

        self.assertEqual(hosts, ["warm"] * 4)
        self.assertEqual(by_repository, "warm")

    def test_parallel_requests_spread_evenly_through_one_endpoint(self):
        peers = [Host(name, slots=4, tokens=10, token_delay=0.05) for name in "abcd"]
        with Cluster(*peers) as cluster:
            with ThreadPoolExecutor(16) as clients:
                results = list(clients.map(cluster.chat, map(str, range(16))))

        self.assertEqual([item.text for item in results], [answer(10)] * 16)
        counts = {name: sum(item.host == name for item in results) for name in "abcd"}
        self.assertEqual(counts, dict.fromkeys("abcd", 4))

    def test_every_protocol_is_forwarded_and_finishes(self):
        messages = [{"role": "user", "content": "x"}]
        requests = {
            "/api/chat": ({"messages": messages}, '"done":true'),
            "/api/generate": ({"prompt": "x"}, '"done":true'),
            "/v1/chat/completions": ({"messages": messages}, "data: [DONE]"),
            "/v1/completions": ({"prompt": "x"}, "data: [DONE]"),
            "/v1/responses": ({"input": "x"}, "response.completed"),
            "/v1/messages": ({"messages": messages, "max_tokens": 9}, "message_stop"),
        }
        with Cluster(Host("peer")) as cluster:
            for path, (body, final) in requests.items():
                for stream in (True, False):
                    with self.subTest(path=path, stream=stream):
                        payload = {"model": MODEL, "stream": stream, **body}
                        with cluster.request(path, payload) as response:
                            text = response.read().decode()
                            self.assertEqual(response.headers["X-MachBoost-Host"], "peer")
                        if stream:
                            self.assertIn(final, text)
                        else:
                            self.assertIn(answer(5).strip(), text)

    def test_follow_up_turns_stay_on_the_host_that_holds_the_prefix(self):
        peers = [Host(name, slots=4) for name in "abcd"]
        with Cluster(*peers) as cluster:
            messages: list[dict[str, str]] = []
            hosts = []
            for turn in range(8):
                messages.append({"role": "user", "content": f"turn {turn}"})
                result = cluster.chat(messages=messages)
                messages.append({"role": "assistant", "content": result.text})
                hosts.append(result.host)

        self.assertEqual(len(set(hosts)), 1, hosts)

    def test_the_gateway_serves_locally_when_it_is_the_best_host(self):
        with Cluster(Host("peer", loaded=False), models=[MODEL], loaded=True) as cluster:
            result = cluster.chat()
            self.assertEqual(result.host, "gateway")
            self.assertEqual(result.text, answer(5))
            self.assertEqual(cluster.gateway.executed, ["hi"])

    def test_model_lists_include_models_that_only_peers_have(self):
        with Cluster(Host("peer")) as cluster:
            openai = [row["id"] for row in cluster.json("/v1/models")["data"]]
            ollama = [row["name"] for row in cluster.json("/api/tags")["models"]]

        for names in (openai, ollama):
            self.assertIn(MODEL, names)
            self.assertIn("qwen2.5:3b", names)

    def test_instructions_saved_on_the_gateway_go_along_to_a_peer(self):
        with Cluster(Host("peer")) as cluster:
            cluster.json(
                "/api/skills", {"name": "Tone", "instructions": "Be brief.", "enabled": True}
            )
            messages = [{"role": "user", "content": "x"}]
            for path, extra in (
                ("/api/chat", {"messages": messages}),
                ("/v1/chat/completions", {"messages": messages}),
                ("/v1/messages", {"messages": messages, "system": "Speak French.", "max_tokens": 9}),
                ("/v1/messages", {
                    "messages": messages, "max_tokens": 9,
                    "system": [{"type": "text", "text": "Speak French."}],
                }),
                ("/v1/responses", {"input": "x", "instructions": "Speak French."}),
            ):
                with self.subTest(path=path, extra=extra):
                    with cluster.request(path, {"model": MODEL, "stream": False, **extra}) as response:
                        response.read()
                        self.assertEqual(response.headers["X-MachBoost-Host"], "peer")
                    system = json.dumps(cluster.peers["peer"].prompts[-1])
                    self.assertEqual(system.count("Be brief."), 1, system)
                    self.assertIn("Speak French." if len(extra) > 1 else "x", system)
            off = {"model": MODEL, "stream": False, "messages": messages, "machboost": {"skills": "off"}}
            cluster.json("/api/chat", off)
            self.assertNotIn("Be brief.", json.dumps(cluster.peers["peer"].prompts[-1]))

    def test_requests_wait_for_room_when_a_peer_takes_only_a_few(self):
        peer = Host("peer", slots=8, tokens=5, token_delay=0.02, key={"max_concurrent": 2, "requests_per_minute": 6000})
        with Cluster(peer) as cluster:
            with ThreadPoolExecutor(10) as clients:
                results = list(clients.map(cluster.chat, map(str, range(10))))
            status = cluster.json("/api/pool/status")

        self.assertEqual([item.text for item in results], [answer(5)] * 10, [item.error for item in results])
        self.assertEqual(status["requests"]["failed"], 0)
        self.assertEqual([host["reserved_requests"] for host in status["hosts"]], [0, 0])

    def test_waiting_for_room_ends_when_it_takes_too_long(self):
        peer = Host("peer", slots=8, tokens=40, token_delay=0.05, key={"max_concurrent": 1, "requests_per_minute": 6000})
        with Cluster(peer, environment={"MACHBOOST_POOL_BUSY_WAIT": "0.5"}) as cluster:
            with ThreadPoolExecutor(3) as clients:
                results = list(clients.map(cluster.chat, map(str, range(3))))

        self.assertEqual(sorted(item.status for item in results), [200, 429, 429])
        self.assertLess(sorted(item.seconds for item in results)[1], 1.5)

    def test_one_server_saved_twice_gets_one_share(self):
        peers = [Host(name, slots=2, tokens=10, token_delay=0.03) for name in ("a", "b")]
        with Cluster(*peers, also={"a again": "a"}) as cluster:
            wait_until(lambda: not cluster.host_status("a again")["online"])
            with ThreadPoolExecutor(8) as clients:
                list(clients.map(cluster.chat, map(str, range(8))))
            self.assertEqual([len(peer.executed) for peer in peers], [4, 4])
            self.assertIn("same server as a", cluster.host_status("a again")["error"])

    def test_workspace_requests_stay_on_the_gateway(self):
        with Cluster(Host("peer")) as cluster:
            result = cluster.chat(workspace_id="missing")
            status = cluster.json("/api/pool/status")
            self.assertEqual(cluster.peers["peer"].executed, [])

        self.assertIsNotNone(result.error)
        self.assertEqual(status["kept_local"], {"workspace": 1})


class PoolSecurityTests(unittest.TestCase):
    def test_client_credentials_never_reach_a_peer(self):
        received = {}

        def capture(listener: socket.socket) -> None:
            while True:
                try:
                    connection, _ = listener.accept()
                except OSError:
                    return
                with connection:
                    data = connection.recv(65536).decode("latin-1")
                    path = data.split(" ")[1]
                    received.setdefault(path, data.lower())
                    body = {
                        "/api/metrics": {"models": []},
                        "/api/catalog": {
                            "models": [{"name": MODEL, "cached": True, "support": "ready"}]
                        },
                    }.get(path, {"done": True})
                    encoded = json.dumps(body).encode()
                    connection.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(encoded)
                        + encoded
                    )

        listener = socket.create_server(("127.0.0.1", 0))
        threading.Thread(target=capture, args=(listener,), daemon=True).start()
        fake = Host("fake")
        fake.config["port"] = listener.getsockname()[1]
        fake.start = lambda: fake  # type: ignore[method-assign]
        with listener, Cluster(fake) as cluster:
            cluster.json(
                "/api/chat",
                {"model": MODEL, "stream": False, "messages": [{"role": "user", "content": "x"}]},
                headers={"X-Api-Key": "client-secret", "Cookie": "session=client-secret"},
            )

        self.assertIn(f"bearer {PEER_TOKEN}", received["/api/chat"])
        for request in received.values():
            self.assertNotIn("gateway-admin-key", request)
            self.assertNotIn("client-secret", request)
        self.assertIn("x-machboost-forwarded: 1", received["/api/chat"])

    def handler(self, *, kind="employee", scopes=("inference",), models=()):
        principal = SimpleNamespace(
            id="key",
            kind=kind,
            permits=lambda scope: scope in scopes,
            permits_model=lambda model: not models or model in models,
        )
        return SimpleNamespace(
            headers={},
            principal=principal,
            models=SimpleNamespace(resolve=lambda model: (model, None)),
            extensions=SimpleNamespace(skill_prompt=lambda _ids: ""),
        )

    def test_team_requests_that_name_files_or_images_stay_on_the_gateway(self):
        text = [{"role": "user", "content": "x"}]
        restricted = {
            "context path": {"messages": text, "options": {"context_paths": ["/etc/hosts"]}},
            "context": {"messages": text, "context": "/etc/hosts"},
            "extension": {"messages": text, "machboost": {"context_paths": ["/etc/hosts"]}},
            "ollama image": {"messages": [{"role": "user", "content": "x", "images": ["/a.png"]}]},
            "prompt image": {"prompt": "x", "images": ["/a.png"]},
            "openai image": {
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "/a"}]}]
            },
            "responses image": {
                "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "/a"}]}]
            },
            "tool result image": {
                "messages": [
                    {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "image"}]}]}
                ]
            },
        }
        for name, payload in restricted.items():
            with self.subTest(name):
                gateway = PoolGateway(StaticHostSource(()))
                gateway._serve = Mock(return_value=True)
                payload = {"model": MODEL, **payload}
                self.assertFalse(gateway.handle_post(self.handler(), "/api/chat", payload))
                self.assertEqual(gateway.status()["kept_local"], {"restricted_input": 1})
                # Its owner may name files, but a peer could not open one that is here.
                here = "/etc/hosts" in json.dumps(payload)
                owner = self.handler(kind="admin", scopes=("inference", "models:write"))
                self.assertEqual(gateway.handle_post(owner, "/api/chat", payload), not here)
                self.assertEqual(gateway.status()["kept_local"].get("local_file", 0), int(here))

        gateway = PoolGateway(StaticHostSource(()))
        gateway._serve = Mock(return_value=True)
        payload = {"model": MODEL, "messages": text, "options": {"temperature": 0}}
        self.assertTrue(gateway.handle_post(self.handler(), "/api/chat", payload))

    def test_a_limited_key_cannot_make_a_peer_fetch_another_model(self):
        for place in ("options", "machboost"):
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": "x"}],
                place: {"backend": "dflash", "draft_model": "stranger/model"},
            }
            for scopes, pooled in ((("inference",), False), (("inference", "models:write"), True)):
                with self.subTest(place=place, scopes=scopes):
                    gateway = PoolGateway(StaticHostSource(()))
                    gateway._serve = Mock(return_value=True)
                    handler = self.handler(scopes=scopes)
                    self.assertEqual(gateway.handle_post(handler, "/api/chat", payload), pooled)

    def test_only_pictures_and_context_are_looked_up_as_files(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as picture:
            part = {"type": "image_url", "image_url": {"url": f"file://{picture.name}"}}
            for payload, here in (
                ({"images": [picture.name]}, True),
                ({"messages": [{"role": "user", "content": "x", "images": [picture.name]}]}, True),
                ({"messages": [{"role": "user", "content": [part]}]}, True),
                ({"messages": [{"role": "user", "content": picture.name}]}, False),
                ({"prompt": picture.name}, False),
                ({"images": ["aGVsbG8="]}, False),
                ({"images": ["https://example.com/a.png"]}, False),
            ):
                with self.subTest(payload=payload):
                    self.assertEqual(names_local_files(payload), here)

    def test_scopes_and_model_limits_apply_before_choosing_a_host(self):
        payload = {"model": MODEL, "messages": [{"role": "user", "content": "x"}]}
        for handler in (self.handler(scopes=("models:read",)), self.handler(models=("other",))):
            gateway = PoolGateway(StaticHostSource(()))
            gateway._serve = Mock()
            with self.assertRaises(TeamAccessError):
                gateway.handle_post(handler, "/api/chat", payload)
            gateway._serve.assert_not_called()

    def test_status_and_inference_require_the_gateway_key(self):
        with Cluster(Host("peer")) as cluster:
            for path, payload in (("/api/pool/status", None), ("/api/chat", {"model": MODEL})):
                with self.subTest(path=path), self.assertRaises(HTTPError) as error:
                    cluster.request(path, payload, token="wrong")
                error.exception.close()
                self.assertEqual(error.exception.code, 401)
            status = json.dumps(cluster.json("/api/pool/status"))

        self.assertNotIn(PEER_TOKEN, status)

    def test_a_forwarded_request_is_not_forwarded_again(self):
        with Cluster(Host("peer"), models=[MODEL]) as cluster:
            with cluster.request(
                "/api/chat",
                {"model": MODEL, "messages": [{"role": "user", "content": "loop"}]},
                headers={"X-MachBoost-Forwarded": "1"},
            ) as response:
                response.read()
            self.assertEqual(cluster.peers["peer"].executed, [])
            self.assertEqual(cluster.gateway.executed, ["loop"])


class PoolFailureTests(unittest.TestCase):
    def test_a_host_that_dies_before_output_is_replaced(self):
        with Cluster(Host("dying", die_at=0), Host("backup", loaded=False)) as cluster:
            result = cluster.chat()
            status = cluster.json("/api/pool/status")

        self.assertEqual((result.text, result.done, result.error), (answer(5), True, None))
        self.assertEqual(result.host, "backup")
        self.assertEqual(status["requests"]["failovers"], 1)

    def test_a_host_that_dies_mid_stream_is_reported_and_not_replayed(self):
        final = {
            "/api/chat": '"done":true',
            "/v1/chat/completions": '"error"',
            "/v1/responses": "response.failed",
            "/v1/messages": "event: error",
        }
        for path, marker in final.items():
            with self.subTest(path=path), Cluster(
                Host("dying", die_at=2), Host("backup", loaded=False)
            ) as cluster:
                payload = {
                    "model": MODEL,
                    "stream": True,
                    "max_tokens": 9,
                    "messages": [{"role": "user", "content": "x"}],
                    "input": "x",
                }
                with cluster.request(path, payload) as response:
                    text = response.read().decode()
                self.assertIn("w1 ", text)
                self.assertIn(marker, text)
                self.assertIn("dying failed", text)
                self.assertNotIn("[DONE]", text)
                self.assertEqual(cluster.peers["backup"].executed, [])

    def test_a_non_streaming_answer_moves_when_its_host_dies(self):
        with Cluster(Host("dying", die_at=2), Host("backup", loaded=False)) as cluster:
            body = cluster.json(
                "/v1/chat/completions",
                {"model": MODEL, "messages": [{"role": "user", "content": "x"}]},
            )

        self.assertEqual(body["choices"][0]["message"]["content"].strip(), answer(5).strip())

    def test_a_hung_host_does_not_delay_other_requests(self):
        with Cluster(Host("hung"), Host("healthy", loaded=False)) as cluster:
            cluster.peers["hung"].signal(signal.SIGSTOP)
            during_detection = cluster.chat("first")
            wait_until(lambda: not cluster.host_status("hung")["online"])
            after = [cluster.chat(str(index)) for index in range(3)]

        self.assertEqual(during_detection.text, answer(5))
        self.assertLess(during_detection.seconds, 6)
        for result in after:
            self.assertEqual((result.host, result.text), ("healthy", answer(5)))
            self.assertLess(result.seconds, 1)

    def test_a_host_that_hangs_mid_stream_ends_with_an_error(self):
        with Cluster(Host("hung", tokens=100, token_delay=0.05)) as cluster:
            timer = threading.Timer(0.5, cluster.peers["hung"].signal, [signal.SIGSTOP])
            timer.start()
            result = cluster.chat()

        self.assertTrue(result.text.startswith("w0 "))
        self.assertIn("stopped responding", result.error or "")
        self.assertLess(result.seconds, 8)

    def test_an_invalid_request_does_not_poison_the_pool(self):
        with Cluster(Host("a"), Host("b")) as cluster:
            for _ in range(3):
                bad = cluster.chat(messages=[{"role": "user", "content": 7}])
                self.assertEqual(bad.status, 400)
            good = cluster.chat()
            hosts = cluster.json("/api/pool/status")["hosts"]

        self.assertEqual(good.text, answer(5))
        self.assertEqual([host["cooldown_seconds"] for host in hosts], [0.0] * 3)

    def test_out_of_memory_moves_to_another_host(self):
        message = "[metal::malloc] Attempting to allocate more than available memory"
        for failure in ({"load_error": message, "loaded": False}, {"generation_error": message}):
            with self.subTest(failure=list(failure)[0]), Cluster(
                Host("small", **failure), Host("large", loaded=False, prefill=0.05)
            ) as cluster:
                results = [cluster.chat(str(index)) for index in range(6)]
                small = cluster.host_status("small")
                attempts = small["failures"]
                self.assertEqual([item.text for item in results], [answer(5)] * 6)
                self.assertEqual({item.host for item in results}, {"large"})
                # One failure is enough; health checks must not clear it.
                self.assertLessEqual(attempts, 1)
                self.assertEqual(bool(small["cooldown_seconds"]), attempts == 1)

    def test_a_gateway_that_cannot_run_the_model_uses_a_peer(self):
        for failure in ("load_error", "generation_error"):
            with self.subTest(failure=failure), Cluster(
                Host("peer", loaded=False),
                models=[MODEL],
                loaded=failure == "generation_error",
                **{failure: "out of memory"},
                environment={"MACHBOOST_POOL_TIE_SECONDS": "0"},
            ) as cluster:
                results = [cluster.chat(str(index)) for index in range(4)]
                self.assertEqual([item.text for item in results], [answer(5)] * 4)

    def test_the_last_host_error_reaches_the_client_when_all_fail(self):
        with Cluster(Host("a", generation_error="broken weights")) as cluster:
            result = cluster.chat()

        self.assertEqual(result.error, "broken weights")

    def test_no_online_host_is_explained_without_downloading_locally(self):
        with Cluster(Host("only")) as cluster:
            cluster.peers["only"].kill()
            wait_until(lambda: not cluster.host_status("only")["online"])
            result = cluster.chat()

        self.assertEqual(result.status, 503)
        self.assertIn("only is unavailable", result.error or "")


class PoolCancellationTests(unittest.TestCase):
    def test_a_client_that_leaves_the_queue_never_runs(self):
        with Cluster(Host("busy", tokens=40, token_delay=0.05)) as cluster:
            peer = cluster.peers["busy"]
            live = ThreadPoolExecutor(1).submit(cluster.chat, "live")
            wait_until(lambda: peer.executed == ["live"])
            host, port = "127.0.0.1", cluster.gateway.config["port"]
            leaving = []
            for index in range(3):
                body = json.dumps(
                    {"model": MODEL, "messages": [{"role": "user", "content": f"left {index}"}]}
                ).encode()
                client = socket.create_connection((host, port))
                client.sendall(
                    b"POST /api/chat HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer "
                    b"gateway-admin-key\r\nContent-Length: %d\r\n\r\n" % len(body) + body
                )
                leaving.append(client)
            wait_until(lambda: cluster.host_status("busy")["queued_requests"] == 3)
            for client in leaving:
                client.close()
            wait_until(lambda: cluster.host_status("busy")["queued_requests"] == 0, timeout=1.5)
            self.assertEqual(live.result().text, answer(40))
            time.sleep(0.3)
            self.assertEqual(peer.executed, ["live"])

    def test_cancel_reaches_the_host_running_the_request(self):
        with Cluster(Host("peer", tokens=200, token_delay=0.05)) as cluster:
            running = ThreadPoolExecutor(1).submit(cluster.chat, request_id="job-1")
            wait_until(lambda: cluster.host_status("peer")["active_requests"] == 1)
            reply = cluster.json("/api/cancel", {"request_id": "job-1"})
            result = running.result(timeout=5)
            wait_until(lambda: cluster.host_status("peer")["active_requests"] == 0)
            status = cluster.host_status("peer")

        self.assertTrue(reply["cancelled"])
        self.assertLess(result.seconds, 5)
        self.assertFalse(result.silently_truncated)
        self.assertEqual(status["failures"], 0)


class ConnectionHostSourceTests(unittest.TestCase):
    def test_devices_connected_later_join_without_a_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ConnectionStore(Path(temporary) / "connections.json")
            store.token = lambda profile: f"token-{profile.name}"  # type: ignore[method-assign]
            source = ConnectionHostSource(store)
            self.assertEqual(list(source.targets()), [])
            store.save("studio", "http://studio.example:11435")
            self.assertEqual(
                [(item.name, item.api_token) for item in source.targets()],
                [("studio", "token-studio")],
            )
            store.path.write_text("not json")
            self.assertEqual([item.name for item in source.targets()], ["studio"])


if __name__ == "__main__":
    unittest.main()
