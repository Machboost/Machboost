from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from unittest.mock import patch
from types import SimpleNamespace

from machboost.accelerator import Accelerator, DraftSettings
from machboost.residency import MemoryAwareResidency, Resident
from machboost.scheduler import RequestAdmissionError
from machboost.server import RequestCancelled, RuntimeManager, model_config


GB = 1_000_000_000


class SizedResidency(MemoryAwareResidency):
    """Gives models a size without needing files on disk."""

    def size_of(self, repositories) -> int:
        return 10 * GB


class Model:
    service = SimpleNamespace(encode=lambda text: tuple(text))

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.closed = False
        self.contexts = []

    def generate_chat(self, messages, *, max_tokens, context=None, on_text=None, **_options):
        self.contexts.append(context)
        self.started.set()
        while not self.release.wait(0.01):
            if on_text is not None:
                on_text("x")
        return "done", {}

    def close(self) -> None:
        self.closed = True


class PlacementTests(unittest.TestCase):
    def place(self, residents, incoming, **limits):
        return MemoryAwareResidency(**limits).place(residents, incoming)

    def test_oldest_idle_model_is_unloaded_first(self) -> None:
        residents = [Resident("new", 1, 20.0, True), Resident("old", 1, 10.0, True)]
        placement = self.place(residents, 1, max_models=2, memory_bytes=100)
        self.assertEqual((placement.evict, placement.fits), (("old",), True))

    def test_memory_cap_unloads_as_many_as_needed(self) -> None:
        residents = [Resident(name, 40, age, True) for age, name in enumerate("abc")]
        placement = self.place(residents, 50, max_models=9, memory_bytes=130)
        self.assertEqual(placement.evict, ("a",))
        self.assertEqual(self.place(residents, 90, max_models=9, memory_bytes=130).evict, tuple("ab"))

    def test_busy_models_are_never_chosen(self) -> None:
        placement = self.place([Resident("busy", 90, 0.0, False)], 50, max_models=9, memory_bytes=100)
        self.assertEqual((placement.evict, placement.fits), ((), False))

    def test_an_oversized_model_may_load_alone(self) -> None:
        self.assertTrue(self.place([], 500, max_models=1, memory_bytes=100).fits)

    def test_ollama_models_count_toward_memory(self) -> None:
        with (
            patch("machboost.residency.cached_repo_path", return_value=None),
            patch("machboost.residency.ollama_model_bytes", return_value=21),
        ):
            self.assertEqual(MemoryAwareResidency().size_of(["muse:30b-mlx"]), 21)

    def test_limits_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            MemoryAwareResidency(max_models=0)


class ServerTerminationTests(unittest.TestCase):
    def test_sigterm_closes_the_server_and_releases_models(self) -> None:
        script = (
            "import sys\n"
            "from machboost.server import RuntimeManager, serve\n"
            "class Model:\n"
            "    def close(self): print('released', flush=True)\n"
            "manager = RuntimeManager(loader=lambda config: Model())\n"
            "manager.get_or_load('org/mlx-a')\n"
            "serve('127.0.0.1', 0, manager=manager, ready=lambda _: print('ready', flush=True))\n"
        )
        with tempfile.TemporaryDirectory() as home:
            process = subprocess.Popen(
                [sys.executable, "-c", script],
                stdout=subprocess.PIPE,
                text=True,
                env={**os.environ, "MACHBOOST_WORKSPACE_HOME": f"{home}/workspaces"},
            )
            self.addCleanup(process.kill)
            self.assertEqual(process.stdout.readline().strip(), "ready")
            time.sleep(0.2)
            process.terminate()
            output, _ = process.communicate(timeout=15)
        self.assertIn("released", output)
        self.assertEqual(process.returncode, 0)

    def test_ollama_models_are_sized_but_not_downloaded_here(self) -> None:
        config = model_config("muse-glimmer:30b-mlx", {})
        self.assertEqual(config.repositories, ())
        self.assertEqual(config.weights, (config.model,))


class ReleaseTests(unittest.TestCase):
    def test_unloading_drops_every_reference_before_clearing_memory(self) -> None:
        alive_when_cleared = []
        manager = RuntimeManager(loader=lambda config: Model())
        self.addCleanup(manager.close)
        entry, _ = manager.get_or_load("org/mlx-a")
        weights = weakref.ref(entry.accelerator)
        mlx = SimpleNamespace(clear_cache=lambda: alive_when_cleared.append(weights()))
        with patch.dict(sys.modules, {"mlx.core": mlx}):
            manager.stop("org/mlx-a")
        self.assertEqual(alive_when_cleared, [None])


class ManagerResidencyTests(unittest.TestCase):
    def manager(self, loader=None, **limits) -> RuntimeManager:
        self.models: dict[str, Model] = {}
        self.loads: list[str] = []

        def load(config):
            self.loads.append(config.model)
            return self.models.setdefault(config.model, Model())

        limits = {"max_models": 2, "memory_bytes": 100 * GB, **limits}
        manager = RuntimeManager(
            loader=loader or load, residency=SizedResidency(**limits), shutdown_timeout=0.3
        )
        self.addCleanup(manager.close)
        return manager

    def chat(self, manager, model, **options):
        return manager.chat(model, [{"role": "user", "content": "x"}], options=options)

    def start(self, function, *args, **options):
        outcome = {}

        def run() -> None:
            try:
                outcome["result"] = function(*args, **options)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, outcome

    def busy(self, manager, model):
        manager.get_or_load(model)
        self.models[model].release.clear()
        thread, outcome = self.start(self.chat, manager, model)
        self.assertTrue(self.models[model].started.wait(1))
        return thread, outcome

    def test_request_settings_share_one_resident_model(self) -> None:
        manager = self.manager()
        for options in (
            {"max_draft_tokens": 1},
            {"ngram": 3, "candidate_limit": 4},
            {"no_boost": True, "strict": True},
            {"context_paths": ["missing-path"]},
            {"draft_model": "owner/unused", "device": "cpu", "verify_mode": "other"},
        ):
            self.chat(manager, "org/mlx-a", **options)
        self.assertEqual(self.loads, ["org/mlx-a"])

    def test_a_model_downloaded_while_loading_is_counted(self) -> None:
        manager = self.manager()
        sizes = iter([0, 7 * GB])
        manager.residency.size_of = lambda _repositories: next(sizes)
        entry, _ = manager.get_or_load("org/mlx-a")
        self.assertEqual(entry.size_bytes, 7 * GB)

    def test_draft_settings_apply_to_one_request_only(self) -> None:
        class Service:
            cache_enabled = True

            def encode(self, text):
                return tuple(text.encode())

        shared = Accelerator(Service())
        view = shared.with_settings(DraftSettings(ngram=5, boost_enabled=False))
        self.assertIs(view.service, shared.service)
        self.assertEqual((view.ngram, view.boost_enabled), (5, False))
        self.assertEqual((shared.ngram, shared.boost_enabled), (DraftSettings().ngram, True))

    def test_least_recently_used_idle_model_is_released(self) -> None:
        manager = self.manager()
        for model in ("org/mlx-a", "org/mlx-b", "org/mlx-a", "org/mlx-c"):
            self.chat(manager, model)
        self.assertEqual({row["model"] for row in manager.ps()}, {"org/mlx-a", "org/mlx-c"})
        self.assertTrue(self.models["org/mlx-b"].closed)

    def test_a_busy_model_is_kept_and_the_next_load_waits(self) -> None:
        manager = self.manager(max_models=1)
        busy, _ = self.busy(manager, "org/mlx-a")
        waiting, outcome = self.start(self.chat, manager, "org/mlx-b")
        time.sleep(0.15)
        self.assertEqual(self.loads, ["org/mlx-a"])
        self.assertFalse(self.models["org/mlx-a"].closed)

        self.models["org/mlx-a"].release.set()
        waiting.join(2)
        busy.join(2)
        self.assertEqual(outcome["result"].text, "done")
        self.assertTrue(self.models["org/mlx-a"].closed)

    def test_waiting_for_room_respects_the_queue_timeout(self) -> None:
        manager = self.manager(max_models=1)
        self.busy(manager, "org/mlx-a")
        with self.assertRaises(RequestAdmissionError) as raised:
            self.chat(manager, "org/mlx-b", queue_timeout=0.05)
        self.assertEqual(raised.exception.reason, "queue_timeout")
        self.models["org/mlx-a"].release.set()

    def test_loading_blocks_neither_status_nor_other_models(self) -> None:
        entered, proceed = threading.Event(), threading.Event()
        loads = []

        def load(config):
            loads.append(config.model)
            if config.model == "org/mlx-slow":
                entered.set()
                proceed.wait(3)
            return Model()

        manager = self.manager(load)
        first, one = self.start(self.chat, manager, "org/mlx-slow")
        self.assertTrue(entered.wait(1))
        second, two = self.start(self.chat, manager, "org/mlx-slow")

        started = time.monotonic()
        manager.metrics()
        self.assertEqual(self.chat(manager, "org/mlx-fast").text, "done")
        self.assertLess(time.monotonic() - started, 1.0)

        proceed.set()
        first.join(2)
        second.join(2)
        self.assertEqual((one["result"].text, two["result"].text), ("done", "done"))
        self.assertEqual(loads.count("org/mlx-slow"), 1)

    def test_a_failed_shared_load_reports_to_everyone_then_retries(self) -> None:
        entered, proceed = threading.Event(), threading.Event()
        attempts = []

        def load(config):
            attempts.append(config.model)
            if len(attempts) == 1:
                entered.set()
                proceed.wait(3)
                raise ValueError("broken weights")
            return Model()

        manager = self.manager(load)
        first, one = self.start(self.chat, manager, "org/mlx-a")
        self.assertTrue(entered.wait(1))
        second, two = self.start(self.chat, manager, "org/mlx-a")
        time.sleep(0.05)
        proceed.set()
        first.join(2)
        second.join(2)
        self.assertEqual({str(one["error"]), str(two["error"])}, {"broken weights"})
        self.assertEqual(self.chat(manager, "org/mlx-a").text, "done")

    def test_a_request_reloads_a_model_evicted_before_it_started(self) -> None:
        manager = self.manager()
        original = manager.get_or_load
        raced = []

        def get_then_evict(*args, **options):
            entry, duration = original(*args, **options)
            if not raced:
                raced.append(entry)
                with manager._lock:
                    detached = manager._detach_idle(entry.config)
                manager._release([detached])
            return entry, duration

        manager.get_or_load = get_then_evict
        self.assertEqual(self.chat(manager, "org/mlx-a").text, "done")
        self.assertEqual(len(self.loads), 2)

    def test_concurrent_mixed_models_complete_within_the_cap(self) -> None:
        manager = self.manager()
        peak = []

        def work(index: int) -> str:
            text = self.chat(manager, f"org/mlx-{index % 5}").text
            peak.append(len(manager.ps()))
            return text

        runs = [self.start(work, index) for index in range(40)]
        for thread, _ in runs:
            thread.join(20)
        self.assertEqual([outcome.get("result") for _, outcome in runs], ["done"] * 40)
        self.assertLessEqual(max(peak), 2)

    def test_shutdown_cancels_running_requests(self) -> None:
        manager = self.manager()
        manager.get_or_load("org/mlx-a")
        self.models["org/mlx-a"].release.clear()
        _, outcome = thread = self.start(
            manager.run_operation,
            "one",
            "chat",
            "org/mlx-a",
            lambda event: manager.chat("org/mlx-a", [], cancel_event=event),
        )
        self.assertTrue(self.models["org/mlx-a"].started.wait(1))
        started = time.monotonic()
        self.assertEqual(manager.shutdown(), 1)
        thread[0].join(1)
        self.assertLess(time.monotonic() - started, 0.3)
        self.assertIsInstance(outcome["error"], RequestCancelled)
        self.assertTrue(self.models["org/mlx-a"].closed)
        with self.assertRaises(RequestAdmissionError):
            manager.get_or_load("org/mlx-b")

    def test_shutdown_gives_up_on_a_request_that_cannot_be_cancelled(self) -> None:
        manager = self.manager()
        entry, _ = manager.get_or_load("org/mlx-a")
        lease = entry.scheduler.acquire()
        started = time.monotonic()
        manager.shutdown()
        self.assertLess(time.monotonic() - started, 1.0)
        # Releasing weights under a running request could crash the process.
        self.assertFalse(self.models["org/mlx-a"].closed)
        entry.scheduler.release(lease.index)


if __name__ == "__main__":
    unittest.main()
