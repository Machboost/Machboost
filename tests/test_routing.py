import json
import socket
import threading
import time
import unittest
from unittest.mock import patch

from machboost.client import MachBoostAPIError, MachBoostClient
from machboost.pool_settings import PoolSettings
from machboost.routing import (
    HostTarget,
    HostSnapshot,
    MachBoostHostPool,
    Outcome,
    RouteRequest,
    ScoredHostRouter,
    classify_response,
    conversation_affinity,
    expected_delay_score,
    probe_host,
)
from machboost.server import LoadedModel, ModelConfig, OperationRegistry, _prompt_tokens_read


class FakeHostClient:
    def __init__(
        self,
        endpoint,
        *,
        timeout,
        api_token,
        fixtures,
    ):
        self.endpoint = endpoint
        self.fixture = fixtures[endpoint]
        self.calls = []

    def metrics(self):
        error = self.fixture.get("probe_error")
        if error:
            raise error
        return {
            "operations": {
                "latency_seconds": {"p50": self.fixture.get("latency", 1.0)},
                "generation_tokens_per_second": self.fixture.get("tokens_per_second", 20.0),
            },
            "models": [
                {
                    "name": "org/coder",
                    "model": "org/coder",
                    "scheduler": {
                        "replicas": self.fixture.get("replicas", 1),
                        "active_requests": self.fixture.get("active", 0),
                        "queued_requests": self.fixture.get("queued", 0),
                    },
                }
            ]
            if self.fixture.get("loaded", True)
            else [],
            "scheduler": {
                "active_requests": self.fixture.get("active", 0),
                "queued_requests": self.fixture.get("queued", 0),
            },
        }

    def catalog(self):
        return [
            {
                "name": "coder",
                "repository": "org/coder",
                "cached": self.fixture.get("cached", True),
                "support": "ready",
            }
        ]

    def chat(self, model, messages, **kwargs):
        self.calls.append(("chat", model))

        def rows():
            error = self.fixture.get("chat_error")
            if error:
                raise error
            if started := self.fixture.get("stream_started"):
                started.set()
            if release := self.fixture.get("stream_release"):
                release.wait(timeout=2)
            for row in self.fixture.get(
                "rows",
                [
                    {"message": {"content": "ok"}, "done": False},
                    {"message": {"content": ""}, "done": True},
                ],
            ):
                yield dict(row)

        return rows()

    def generate(self, model, prompt, **kwargs):
        return self.chat(model, [{"role": "user", "content": prompt}], **kwargs)

    def load(self, model, **kwargs):
        self.calls.append(("load", model))
        error = self.fixture.get("load_error")
        if error:
            raise error
        return {"instance": {"model": model, "backend": "mlx"}}

    def show(self, model, **kwargs):
        return {"model": model}

    def pull(self, model, **kwargs):
        return {"model": model}

    def stop(self, model=None):
        return {"unloaded": 1}


class HostPoolTests(unittest.TestCase):
    def pool(self, fixtures):
        targets = [
            HostTarget(key, key, endpoint, "token")
            for key, endpoint in (
                ("studio", "http://studio:11435"),
                ("laptop", "http://laptop:11435"),
            )
        ]
        clients = {}

        def factory(endpoint, **kwargs):
            client = FakeHostClient(endpoint, fixtures=fixtures, **kwargs)
            clients[endpoint] = client
            return client

        return MachBoostHostPool(targets, client_factory=factory, probe_ttl=0), clients

    def test_expected_delay_accounts_for_queue_capacity_reservations_and_residency(self):
        idle = expected_delay_score(
            round_trip_seconds=0.01,
            service_seconds=1,
            active_requests=0,
            queued_requests=0,
            replicas=1,
            reserved_requests=0,
            model_loaded=True,
        )
        busy = expected_delay_score(
            round_trip_seconds=0.01,
            service_seconds=1,
            active_requests=2,
            queued_requests=3,
            replicas=1,
            reserved_requests=1,
            model_loaded=True,
        )
        cold = expected_delay_score(
            round_trip_seconds=0.01,
            service_seconds=1,
            active_requests=0,
            queued_requests=0,
            replicas=1,
            reserved_requests=0,
            model_loaded=False,
        )

        self.assertEqual(idle, 1.01)
        self.assertGreater(busy, idle)
        self.assertGreater(cold, idle)

    def test_pool_routes_to_loaded_host_with_lower_expected_delay(self):
        pool, _ = self.pool(
            {
                "http://studio:11435": {"active": 4, "queued": 2, "latency": 2.0},
                "http://laptop:11435": {"active": 0, "queued": 0, "latency": 0.5},
            }
        )

        rows = list(pool.chat("coder", [{"role": "user", "content": "hello"}]))

        self.assertEqual(pool.last_route.target.id, "laptop")
        fabric = rows[-1]["machboost"]["fabric"]
        self.assertEqual(fabric["host_id"], "laptop")
        self.assertEqual(fabric["attempts"], 1)

    def test_concurrent_streams_reserve_capacity_before_second_route(self):
        started = threading.Event()
        release = threading.Event()
        pool, clients = self.pool(
            {
                "http://studio:11435": {"latency": 0.5},
                "http://laptop:11435": {
                    "latency": 0.5,
                    "stream_started": started,
                    "stream_release": release,
                },
            }
        )
        # Equal hosts are chosen at random, so pick the gated one first.
        pool.router._choose = lambda probes: probes[0]
        first_rows = []

        def consume_first():
            first_rows.extend(
                pool.chat("coder", [{"role": "user", "content": "first"}])
            )

        worker = threading.Thread(target=consume_first)
        worker.start()
        self.assertTrue(started.wait(timeout=1))
        second_rows = list(
            pool.chat("coder", [{"role": "user", "content": "second"}])
        )
        release.set()
        worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        self.assertTrue(first_rows)
        self.assertEqual(
            second_rows[-1]["machboost"]["fabric"]["host_id"],
            "studio",
        )
        self.assertEqual(clients["http://laptop:11435"].calls, [("chat", "coder")])
        self.assertEqual(clients["http://studio:11435"].calls, [("chat", "coder")])

    def test_pool_fails_over_when_selected_host_fails_before_first_event(self):
        pool, clients = self.pool(
            {
                "http://studio:11435": {
                    "latency": 0.1,
                    "chat_error": MachBoostAPIError("overloaded", status=503),
                },
                "http://laptop:11435": {"latency": 1.0},
            }
        )

        rows = list(pool.chat("coder", [{"role": "user", "content": "hello"}]))

        self.assertEqual(pool.last_route.target.id, "laptop")
        self.assertEqual(rows[-1]["machboost"]["fabric"]["attempts"], 2)
        self.assertEqual(clients["http://studio:11435"].calls, [("chat", "coder")])
        self.assertEqual(clients["http://laptop:11435"].calls, [("chat", "coder")])

    def test_pool_does_not_replay_after_streaming_output(self):
        pool, clients = self.pool(
            {
                "http://studio:11435": {
                    "latency": 0.1,
                    "rows": [
                        {"message": {"content": "partial"}, "done": False},
                    ],
                },
                "http://laptop:11435": {"latency": 1.0},
            }
        )
        original = clients["http://studio:11435"].chat

        def interrupted(model, messages, **kwargs):
            def rows():
                yield {"message": {"content": "partial"}, "done": False}
                raise MachBoostAPIError("lost connection", status=503)

            return rows()

        clients["http://studio:11435"].chat = interrupted

        with self.assertRaises(MachBoostAPIError):
            list(pool.chat("coder", [{"role": "user", "content": "hello"}]))

        self.assertEqual(clients["http://laptop:11435"].calls, [])
        clients["http://studio:11435"].chat = original

    def test_route_status_reports_offline_and_unsupported_hosts(self):
        pool, _ = self.pool(
            {
                "http://studio:11435": {
                    "probe_error": MachBoostAPIError("offline", status=503)
                },
                "http://laptop:11435": {"cached": False},
            }
        )

        status = pool.route_status("coder")

        self.assertIsNone(status["selected"])
        by_id = {row["id"]: row for row in status["hosts"]}
        self.assertFalse(by_id["studio"]["online"])
        self.assertFalse(by_id["laptop"]["supports_model"])

    def test_one_bad_request_leaves_the_host_available(self):
        pool, clients = self.pool(
            {
                "http://studio:11435": {"chat_error": MachBoostAPIError("bad", status=400)},
                "http://laptop:11435": {"cached": False, "loaded": False},
            }
        )
        with self.assertRaises(MachBoostAPIError):
            list(pool.chat("coder", []))
        del clients["http://studio:11435"].fixture["chat_error"]

        self.assertTrue(list(pool.chat("coder", []))[-1]["done"])

    def test_health_checks_do_not_end_a_cooldown(self):
        pool, clients = self.pool(
            {
                "http://studio:11435": {
                    "latency": 0.1,
                    "chat_error": MachBoostAPIError("broken", status=500),
                },
                "http://laptop:11435": {"latency": 5.0},
            }
        )
        for _ in range(4):
            self.assertTrue(list(pool.chat("coder", []))[-1]["done"])

        self.assertEqual(len(clients["http://studio:11435"].calls), 1)

    def test_a_host_without_a_saved_key_never_receives_this_macs_token(self):
        with patch.dict("os.environ", {"MACHBOOST_API_TOKEN": "admin-secret"}):
            pool = MachBoostHostPool([HostTarget("a", "a", "http://a:1")])

        for client in (*pool._clients.values(), *pool._probe_clients.values()):
            self.assertNotIn("Authorization", client._headers())

    def test_a_hung_host_costs_one_short_check(self):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)

        def factory(endpoint, **kwargs):
            if endpoint.startswith("http://127"):
                return MachBoostClient(endpoint, **kwargs)
            return FakeHostClient(endpoint, fixtures={endpoint: {}}, **kwargs)

        pool = MachBoostHostPool(
            [
                HostTarget("hung", "hung", f"http://127.0.0.1:{listener.getsockname()[1]}"),
                HostTarget("ok", "ok", "http://ok:1"),
            ],
            client_factory=factory,
            settings=PoolSettings(probe_timeout=0.2),
        )
        started = time.monotonic()
        rows = list(pool.chat("coder", []))

        self.assertEqual(rows[-1]["machboost"]["fabric"]["host_id"], "ok")
        self.assertLess(time.monotonic() - started, 1.5)


class StreamCompletionTests(unittest.TestCase):
    def read(self, body):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)

        def serve():
            connection, _ = listener.accept()
            with connection:
                request = b""
                while not request.endswith(b"}"):
                    request += connection.recv(65536)
                connection.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + body)

        threading.Thread(target=serve, daemon=True).start()
        client = MachBoostClient(f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=3)
        return client.chat("coder", [{"role": "user", "content": "x"}])

    def test_a_clean_close_without_a_final_row_is_an_error(self):
        for body in (b"", b'{"message":{"content":"a"},"done":false}\n'):
            with self.subTest(body=body), self.assertRaises(MachBoostAPIError) as error:
                list(self.read(body))
            self.assertEqual(error.exception.code, "stream_truncated")

    def test_a_finished_stream_is_returned(self):
        self.assertEqual(list(self.read(b'{"done":true}\n')), [{"done": True}])


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.targets = [HostTarget(name, name, f"http://{name}:1") for name in ("a", "b")]
        self.router = ScoredHostRouter(
            self.targets, clock=lambda: self.now, choose=lambda probes: probes[0]
        )

    def host(
        self, name, *, active=0, queued=0, capacity=1, rate=50.0, reading=None, loaded=True, **row
    ):
        scheduler = {"active_requests": active, "queued_requests": queued, "replicas": 1}
        if capacity is not None:
            scheduler["capacity"] = capacity
        speed = {"requests": 5, "tokens_per_second": rate, "prompt_tokens_per_second": reading}
        by_model = {"coder": speed} if rate else {}
        self.router.observe(
            name,
            HostSnapshot(
                online=True,
                started_at=self.now,
                metrics={
                    "operations": {"by_model": by_model},
                    "models": [{"model": "org/coder", "scheduler": scheduler}] if loaded else [],
                    "scheduler": scheduler,
                },
                catalog=(
                    {"name": "coder", "repository": "org/coder", "cached": True, "support": "ready"},
                ),
            ),
        )

    def choose(self, **request):
        lease = self.router.select(RouteRequest(model="coder", **request))
        self.router.release(lease)
        return lease.target.id

    def test_the_real_server_payload_shows_an_alias_as_resident(self):
        entry = LoadedModel(
            config=ModelConfig(model="org/coder", backend="mlx", replicas=3),
            accelerator=object(),
            replica_accelerators=(object(), object(), object()),
            loaded_at=0, last_used_at=0, keep_alive=-1, load_duration_s=0,
        )
        operations = OperationRegistry()
        operation = operations.begin("one", "chat", "coder")
        operations.finish(operation, status="completed", generated_tokens=40, generation_seconds=1.0)
        payload = {"models": [entry.to_dict(0)], "operations": operations.snapshot()}
        self.host("a")
        self.router.observe(
            "a",
            HostSnapshot(
                online=True,
                started_at=self.now,
                metrics=json.loads(json.dumps(payload)),
                catalog=({"name": "coder", "repository": "org/coder", "cached": True},),
            ),
        )
        probe = next(
            item
            for item in self.router.ranked(RouteRequest(model="coder"))
            if item.target.id == "a"
        )

        self.assertTrue(probe.model_loaded)
        self.assertEqual((probe.replicas, probe.capacity), (3, 3))
        self.assertGreater(probe.generation_tokens_per_second, 0)

    def test_a_partly_used_batch_beats_a_full_single_slot(self):
        self.host("a", active=3, capacity=16)
        self.host("b", active=1, capacity=1)
        self.assertEqual(self.choose(), "a")

    def test_a_growing_batch_eventually_loses_to_an_idle_host(self):
        self.host("a", active=12, capacity=16)
        self.host("b", active=0, capacity=16, rate=30)
        self.assertEqual(self.choose(), "b")

    def test_hosts_without_capacity_fall_back_to_replicas(self):
        self.host("a", active=1, capacity=None)
        self.host("b", active=1, capacity=16)
        self.assertEqual(self.choose(), "b")

    def test_an_unknown_cold_host_is_not_assumed_fast(self):
        self.host("a", rate=20)
        self.host("b", rate=None, loaded=False)
        self.assertEqual(self.choose(), "a")

    def test_own_requests_are_counted_once(self):
        self.host("a", rate=100)
        self.host("b", rate=30)
        lease = self.router.select(RouteRequest(model="coder"))
        before = self.router.ranked(RouteRequest(model="coder"))
        self.now += 1
        self.host("a", rate=100, active=1)
        after = self.router.ranked(RouteRequest(model="coder"))
        self.assertEqual([item.score for item in before], [item.score for item in after])
        self.router.release(lease)
        idle = self.router.ranked(RouteRequest(model="coder"))[0]
        self.assertLess(idle.score, before[0].score)

    def test_a_conversation_moves_only_when_waiting_costs_more_than_prefill(self):
        messages = [{"role": "user", "content": "one"}]
        _, remember = conversation_affinity("coder", None, messages)
        self.host("a")
        self.host("b")
        self.assertEqual(self.choose(remember_keys=remember), "a")
        messages += [{"role": "assistant", "content": "1"}, {"role": "user", "content": "two"}]
        lookup, _ = conversation_affinity("coder", None, messages)
        self.host("a", active=1, rate=100)
        self.host("b", rate=100)
        self.assertEqual(
            self.choose(affinity_keys=lookup, prompt_characters=40_000), "a"
        )
        self.assertEqual(self.choose(affinity_keys=lookup, prompt_characters=100), "b")

    def test_moved_cache_markers_do_not_change_a_conversation(self):
        first = [{"role": "user", "content": [{"type": "text", "text": "a", "cache_control": {}}]}]
        later = [
            {"role": "user", "content": [{"type": "text", "text": "a"}]},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
        _, remember = conversation_affinity("m", "s", first)
        lookup, _ = conversation_affinity("m", "s", later)
        self.assertIn(remember[0], lookup)
        self.assertEqual(conversation_affinity("m", "s", first)[0], ())
        self.assertFalse(set(remember) & set(conversation_affinity("m", "other", later)[0]))

    def test_repeated_failures_lengthen_the_cooldown_and_success_ends_it(self):
        self.host("a")
        delays = []
        for _ in range(4):
            lease = self.router.select(RouteRequest(model="coder"), exclude=("b",))
            self.router.report(lease, Outcome.HOST_FAILED)
            self.router.release(lease)
            delay = self.router.host_status(RouteRequest(model="coder"))[0]["cooldown_seconds"]
            delays.append(delay)
            self.now += delay
            self.host("a")
        self.assertEqual(delays, [10, 20, 40, 60])
        lease = self.router.select(RouteRequest(model="coder"), exclude=("b",))
        self.router.report(lease, Outcome.SUCCESS)
        self.assertEqual(self.router.host_status(RouteRequest(model="coder"))[0]["failures"], 0)

    def test_a_denied_model_is_skipped_only_for_that_model(self):
        self.host("a")
        self.host("b", active=1)
        lease = self.router.select(RouteRequest(model="coder"))
        self.assertEqual(lease.target.id, "a")
        self.router.report(lease, classify_response(403, "model_denied"))
        self.router.release(lease)
        self.assertEqual(self.choose(), "b")
        other = self.router.select(RouteRequest(model="other", require_support=False))
        self.assertEqual(other.target.id, "a")

    def test_one_missed_check_keeps_a_host_but_a_refused_connection_does_not(self):
        for refused, online in ((False, True), (True, False)):
            with self.subTest(refused=refused):
                self.host("a")
                self.router.observe(
                    "a", HostSnapshot(online=False, started_at=self.now, refused=refused)
                )
                status = self.router.host_status(RouteRequest(model="coder"))
                self.assertEqual(next(h for h in status if h["id"] == "a")["online"], online)

    def test_a_host_that_blocks_metrics_while_loading_stays_online(self):
        class LoadingClient:
            def metrics(self):
                raise MachBoostAPIError("timed out", code="timeout")

            def health(self):
                return {"status": "ok"}

        self.host("a")
        for _ in range(5):
            self.router.observe("a", probe_host(LoadingClient()))
        self.assertEqual(self.choose(), "a")

    def speeds(self, **finish):
        operations = OperationRegistry()
        operation = operations.begin("one", "chat", "coder")
        operations.finish(operation, status="completed", **finish)
        return operations.snapshot()["by_model"]

    def test_speed_is_measured_while_writing_and_reading_only(self):
        # It waited a minute and loaded a model, and then wrote 100 tokens in two seconds.
        now = [0.0]
        operations = OperationRegistry(clock=lambda: now[0])
        operation = operations.begin("one", "chat", "coder")
        now[0] = 60.0
        operations.finish(
            operation, status="completed", generated_tokens=100, generation_seconds=2.0,
            prompt_tokens=1_000, prompt_seconds=0.5,
        )
        self.assertEqual(
            operations.snapshot()["by_model"],
            {"coder": {"requests": 1, "tokens_per_second": 50.0, "prompt_tokens_per_second": 2_000.0}},
        )

    def test_short_answers_and_prompts_say_nothing_about_speed(self):
        self.assertEqual(self.speeds(generated_tokens=2, generation_seconds=0.5), {})
        self.assertEqual(self.speeds(generated_tokens=100, generation_seconds=0.0), {})
        speed = self.speeds(
            generated_tokens=100, generation_seconds=1.0, prompt_tokens=9, prompt_seconds=1.0
        )
        self.assertIsNone(speed["coder"]["prompt_tokens_per_second"])

    def test_text_from_the_cache_was_not_read(self):
        self.assertEqual(_prompt_tokens_read({"prompt_tokens": 900, "prompt_eval_tokens": 100}), 100)
        self.assertEqual(
            _prompt_tokens_read({"prompt_tokens": 900, "prompt_cache_prefix_tokens": 700}), 200
        )
        self.assertEqual(_prompt_tokens_read({}), 0)

    def test_a_slow_spell_is_forgotten(self):
        operations = OperationRegistry()
        for index, seconds in enumerate([10.0] * 40 + [1.0] * 20):
            operation = operations.begin(str(index), "chat", "coder")
            operations.finish(
                operation, status="completed", generated_tokens=100, generation_seconds=seconds
            )
        self.assertEqual(operations.snapshot()["by_model"]["coder"]["tokens_per_second"], 100.0)

    def test_a_long_prompt_goes_to_the_host_that_reads_faster(self):
        self.host("a", rate=60, reading=200)
        self.host("b", rate=40, reading=2_000)
        self.assertEqual(self.choose(prompt_characters=100), "a")
        self.assertEqual(self.choose(prompt_characters=40_000), "b")

    def test_a_full_host_gets_the_next_request_as_soon_as_one_ends(self):
        self.host("a", capacity=8)
        self.host("b", loaded=False, capacity=8)
        request = RouteRequest(model="coder")
        held = [self.router.select(request, exclude=("b",)) for _ in range(3)]
        self.router.report(held[2], Outcome.BUSY)
        self.router.release(held[2])
        self.assertIsNone(self.router.select(request, exclude=("b",)))
        self.assertTrue(self.router.wait_for_room(request, 0.0, exclude=("b",)))
        # Another host may be used meanwhile, even one that has to load the model first.
        self.assertEqual(self.choose(), "b")
        self.router.release(held[0])
        self.assertFalse(self.router.wait_for_room(request, 0.0, exclude=("b",)))
        self.assertEqual(self.router.select(request, exclude=("b",)).target.id, "a")

    def test_waiting_for_room_ends_when_a_request_does(self):
        self.host("a")
        request = RouteRequest(model="coder")
        held = [self.router.select(request, exclude=("b",)) for _ in range(2)]
        self.router.report(held[1], Outcome.BUSY)
        self.router.release(held[1])
        threading.Timer(0.05, self.router.release, (held[0],)).start()
        started = time.monotonic()
        self.assertTrue(self.router.wait_for_room(request, 5.0, exclude=("b",)))
        self.assertLess(time.monotonic() - started, 2.0)

    def test_failures_are_attributed_to_the_right_side(self):
        cases = {
            (None, None): Outcome.HOST_FAILED,
            (400, None): Outcome.REQUEST_FAILED,
            (404, None): Outcome.REQUEST_FAILED,
            (409, "request_cancelled"): Outcome.REQUEST_FAILED,
            (401, "unauthorized"): Outcome.HOST_FAILED,
            (403, "model_denied"): Outcome.DENIED,
            (429, "rate_limited"): Outcome.BUSY,
            (503, "queue_full"): Outcome.BUSY,
            (503, "host_failure"): Outcome.HOST_FAILED,
        }
        for (status, code), outcome in cases.items():
            with self.subTest(status=status, code=code):
                self.assertIs(classify_response(status, code), outcome)


class PoolSettingsTests(unittest.TestCase):
    def test_environment_overrides_are_typed_and_validated(self):
        settings = PoolSettings.from_env(
            {"MACHBOOST_POOL_PROBE_TIMEOUT": "0.5", "MACHBOOST_POOL_OFFLINE_AFTER": "3"}
        )
        self.assertEqual((settings.probe_timeout, settings.offline_after), (0.5, 3))
        for value in ("0", "-1", "nan", "soon"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PoolSettings.from_env({"MACHBOOST_POOL_PROBE_TIMEOUT": value})


if __name__ == "__main__":
    unittest.main()
