from concurrent.futures import ThreadPoolExecutor
import importlib.util
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from machboost.batching import (
    MAX_RESUMES,
    BatchCancelled,
    BatchEngine,
    BatchRequest,
    BatchToken,
    BatchedAccelerator,
    MLXBatchBackend,
    PrefillPacer,
    PromptCacheSettings,
    RecentArrivals,
    validate_max_batch,
)
from machboost.lanes import PromptState
from machboost.scheduler import ReplicaPool
from machboost.server import batch_request_options


# Longer than a busy test machine needs to schedule a thread.
PATIENT_SECONDS = 2.0


class OnTheirWay:
    """Says that requests are on their way until this many were handed in."""

    def __init__(self, count):
        self._left = count
        self._lock = threading.Lock()

    def announce(self):
        pass

    def withdraw(self):
        with self._lock:
            self._left -= 1

    def expected(self):
        return self._left > 0


class LastOnesAreIn:
    """Says that nobody else is coming once the last requests were handed in, not before."""

    def __init__(self):
        self.asked = 0
        self.handed_in = threading.Event()

    def announce(self):
        pass

    def withdraw(self):
        pass

    def expected(self):
        self.asked += 1
        if self.asked == 1:
            return True
        self.handed_in.wait(PATIENT_SECONDS)
        return False


class CountingBackend:
    """Each request emits prompt[0]+1, prompt[0]+2, ... one token per step."""

    def __init__(self, service=None, *, max_batch=4, room=True):
        self.active = {}
        self.next_uid = 0
        self.widths = []
        self.removed = []
        self.resets = 0
        self.idles = 0
        self.trims = 0
        self.room = room
        self.fail_next = False
        # Steps after which the GPU gives up, as it does when memory runs out.
        self.gpu_failures = set()
        self.steps = 0
        self.gate = threading.Event()
        self.gate.set()

    def insert(self, request):
        if request.prompt[0] < 0:
            raise ValueError("bad prompt")
        uid, self.next_uid = self.next_uid, self.next_uid + 1
        self.active[uid] = [request, len(request.written)]
        return uid

    def recoverable(self, error):
        return "out of memory" in str(error)

    def step(self):
        self.gate.wait(5)
        self.steps += 1
        if self.steps in self.gpu_failures:
            raise RuntimeError("out of memory")
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("metal error")
        self.widths.append(len(self.active))
        results = []
        for uid, state in list(self.active.items()):
            request, count = state
            state[1] += 1
            reason = "length" if count + 1 >= request.max_tokens else None
            results.append((uid, BatchToken(request.prompt[0] + count + 1, reason)))
            if reason:
                del self.active[uid]
        return results

    def remove(self, uids):
        self.removed.extend(uids)
        for uid in uids:
            self.active.pop(uid, None)

    def has_room(self):
        return self.room

    def reset(self):
        self.resets += 1
        self.active.clear()

    def trim(self):
        self.trims += 1

    def idle(self):
        self.idles += 1

    def close(self):
        self.active.clear()


class BatchEngineTests(unittest.TestCase):
    def engine(self, **options):
        engine = BatchEngine(max_batch=options.pop("max_batch", 4))
        engine.backend = CountingBackend(**options)
        self.addCleanup(engine.close)
        return engine, engine.backend

    def run_all(self, engine, starts, max_tokens=5):
        results = {}

        def run(start):
            request = BatchRequest((start,), max_tokens)
            results[start] = [event.token for event in engine.stream(request)]

        threads = [threading.Thread(target=run, args=(start,)) for start in starts]
        for thread in threads:
            thread.start()
        return threads, results

    def test_requests_share_steps_and_keep_their_own_tokens(self):
        engine, backend = self.engine()
        backend.gate.clear()
        threads, results = self.run_all(engine, (100, 200, 300))
        time.sleep(0.05)
        backend.gate.set()
        for thread in threads:
            thread.join(5)
        for start in (100, 200, 300):
            self.assertEqual(results[start], [start + n for n in range(1, 6)])
        self.assertGreater(max(backend.widths), 1)

    def test_batch_width_is_bounded(self):
        engine, backend = self.engine(max_batch=2)
        threads, results = self.run_all(engine, range(0, 600, 100))
        for thread in threads:
            thread.join(5)
        self.assertEqual(len(results), 6)
        self.assertLessEqual(max(backend.widths), 2)

    def test_memory_pressure_serializes_but_never_starves(self):
        engine, backend = self.engine(room=False)
        threads, results = self.run_all(engine, (100, 200, 300))
        for thread in threads:
            thread.join(5)
        self.assertEqual(len(results), 3)
        self.assertEqual(max(backend.widths), 1)

    def test_cancelling_one_request_leaves_others_running(self):
        engine, backend = self.engine()
        cancel = threading.Event()
        stream = engine.stream(BatchRequest((0,), 1_000_000), cancel_event=cancel)
        next(stream)
        other = engine.stream(BatchRequest((500,), 3))
        self.assertEqual([event.token for event in other], [501, 502, 503])
        stream.close()
        deadline = time.monotonic() + 5
        while not backend.removed and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(backend.removed, [0])

    def test_cancellation_is_noticed_before_the_first_token(self):
        engine, backend = self.engine()
        backend.gate.clear()
        self.addCleanup(backend.gate.set)
        cancel = threading.Event()
        threading.Timer(0.05, cancel.set).start()
        with self.assertRaises(BatchCancelled):
            list(engine.stream(BatchRequest((0,), 5), cancel_event=cancel))

    def test_a_failed_step_reports_errors_and_recovers(self):
        engine, backend = self.engine()
        backend.fail_next = True
        with self.assertRaisesRegex(RuntimeError, "metal error"):
            list(engine.stream(BatchRequest((0,), 5)))
        self.assertEqual(backend.resets, 1)
        self.assertEqual(len(list(engine.stream(BatchRequest((0,), 5)))), 5)

    def test_replies_go_on_where_they_stopped_when_the_gpu_gives_up(self):
        engine, backend = self.engine()
        backend.gpu_failures = {3, 5}
        backend.gate.clear()
        with mock.patch("machboost.batching.RESUME_PAUSE_SECONDS", 0):
            threads, results = self.run_all(engine, (100, 200, 300, 400))
            time.sleep(0.05)
            backend.gate.set()
            for thread in threads:
                thread.join(5)
            for start in (100, 200, 300, 400):
                self.assertEqual(results[start], [start + n for n in range(1, 6)])
            self.assertEqual(backend.resets, 2)
            # Half as many at a time, until there is nothing left to do.
            self.assertEqual(max(backend.widths[2:]), 2)
            deadline = time.monotonic() + 5
            while not backend.idles and time.monotonic() < deadline:
                time.sleep(0.005)
        self.assertEqual(engine._limit, 4)

    def test_a_reply_is_not_resumed_forever(self):
        engine, backend = self.engine()
        backend.gpu_failures = set(range(100))
        with mock.patch("machboost.batching.RESUME_PAUSE_SECONDS", 0):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                list(engine.stream(BatchRequest((0,), 5)))
        self.assertEqual(backend.resets, MAX_RESUMES + 1)

    def test_an_engine_that_cannot_recover_tells_everyone(self):
        engine, backend = self.engine()

        def reset():
            raise RuntimeError("no memory left")

        backend.reset = reset
        backend.fail_next = True
        with self.assertRaisesRegex(RuntimeError, "metal error"):
            list(engine.stream(BatchRequest((0,), 5)))
        engine._thread.join(5)
        self.assertFalse(engine._thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            list(engine.stream(BatchRequest((0,), 5)))

    def test_requests_waiting_behind_a_broken_engine_get_the_reason(self):
        engine, backend = self.engine()
        backend.gate.clear()
        backend.fail_next = True

        def reset():
            raise RuntimeError("no memory left")

        backend.reset = reset
        errors = []

        def ask():
            try:
                list(engine.stream(BatchRequest((0,), 5)))
            except RuntimeError as error:
                errors.append(str(error))

        threads = [threading.Thread(target=ask) for _ in range(9)]
        for thread in threads:
            thread.start()
        time.sleep(0.1)
        backend.gate.set()
        for thread in threads:
            thread.join(5)
        self.assertEqual(len(errors), 9)
        self.assertTrue({"metal error"} < set(errors) <= {"metal error", "no memory left"})

    def test_requests_that_arrive_together_start_together(self):
        # The engine may wait far longer than a slow machine needs to hand three requests in.
        arrivals = OnTheirWay(3)
        backend = CountingBackend(max_batch=4)
        engine = BatchEngine(max_batch=4, arrivals=arrivals, gather_seconds=PATIENT_SECONDS)
        self.addCleanup(engine.close)
        engine.enable(lambda **_: backend)

        def ask(index):
            time.sleep(0.004 * index)  # Each needs a little longer to get ready.
            list(engine.stream(BatchRequest((index * 10,), 3)))

        threads = [threading.Thread(target=ask, args=(index,)) for index in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(4 * PATIENT_SECONDS)
        self.assertEqual(backend.widths, [3, 3, 3])

    def test_requests_handed_in_while_the_engine_wakes_up_start_with_the_others(self):
        arrivals = LastOnesAreIn()
        backend = CountingBackend(max_batch=4)
        engine = BatchEngine(max_batch=4, arrivals=arrivals, gather_seconds=PATIENT_SECONDS)
        self.addCleanup(engine.close)
        engine.enable(lambda **_: backend)
        threads = [
            threading.Thread(target=lambda index=index: list(engine.stream(BatchRequest((index * 10,), 3))))
            for index in range(3)
        ]

        def wait_until(reached):
            deadline = time.monotonic() + PATIENT_SECONDS
            while not reached() and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertTrue(reached())

        threads[0].start()
        wait_until(lambda: arrivals.asked == 1)  # The engine waits for more.
        threads[1].start()
        wait_until(lambda: arrivals.asked == 2)  # It took one, and asks whether to go on.
        threads[2].start()
        wait_until(lambda: engine._inbox.qsize() == 1)  # The last one is in, not yet taken.
        arrivals.handed_in.set()
        for thread in threads:
            thread.join(4 * PATIENT_SECONDS)
        self.assertEqual(backend.widths, [3, 3, 3])

    def test_a_request_alone_does_not_wait(self):
        arrivals = RecentArrivals()
        engine = BatchEngine(max_batch=4, arrivals=arrivals, gather_seconds=PATIENT_SECONDS)
        self.addCleanup(engine.close)
        engine.enable(lambda **_: CountingBackend(max_batch=4))
        arrivals.announce()
        started = time.perf_counter()
        list(engine.stream(BatchRequest((0,), 2)))
        self.assertLess(time.perf_counter() - started, PATIENT_SECONDS / 2)

    def test_a_request_that_takes_long_to_prepare_holds_nobody_back(self):
        now = [0.0]
        arrivals = RecentArrivals(window_seconds=0.05, clock=lambda: now[0])
        arrivals.announce()
        self.assertTrue(arrivals.expected())
        now[0] = 0.06
        self.assertFalse(arrivals.expected())
        arrivals.announce()
        arrivals.withdraw()
        self.assertFalse(arrivals.expected())

    def test_buffers_are_kept_until_the_engine_has_rested(self):
        engine, backend = self.engine()
        list(engine.stream(BatchRequest((0,), 2)))
        deadline = time.monotonic() + PATIENT_SECONDS
        while not backend.idles and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual((backend.idles, backend.trims), (1, 0))

    def test_a_rejected_request_does_not_affect_the_batch(self):
        engine, _ = self.engine()
        with self.assertRaisesRegex(ValueError, "bad prompt"):
            list(engine.stream(BatchRequest((-1,), 5)))
        self.assertEqual(len(list(engine.stream(BatchRequest((0,), 2)))), 2)

    def test_exclusive_calls_run_on_the_model_thread(self):
        engine, _ = self.engine()
        names = {engine.call(lambda: threading.current_thread().name) for _ in range(3)}
        self.assertEqual(names, {"machboost-batch"})
        with self.assertRaisesRegex(KeyError, "x"):
            engine.call(lambda: {}["x"])

    def test_closing_fails_pending_work_and_rejects_new_work(self):
        engine, _ = self.engine()
        stream = engine.stream(BatchRequest((0,), 1_000_000))
        next(stream)
        engine.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            for _ in stream:
                pass
        with self.assertRaisesRegex(RuntimeError, "closed"):
            next(engine.stream(BatchRequest((0,), 1)))

    def test_max_batch_is_validated(self):
        for value in (0, 65, -1):
            with self.assertRaises(ValueError):
                validate_max_batch(value)


def prompts(*unread, waited=0.0):
    return [PromptState(uid, tokens, waited) for uid, tokens in enumerate(unread)]


class PrefillPacerTests(unittest.TestCase):
    def pacer(self, rate=4_096, **options):
        pacer = PrefillPacer(**options)
        pacer.record_prefill(rate, 1.0)
        pacer.record_decode(0.4)  # Leaves a tenth of a second owed.
        return pacer

    def test_steps_follow_measured_speed_and_stay_bounded(self):
        pacer = PrefillPacer(busy_seconds=0.15, idle_seconds=1.0)
        self.assertEqual(pacer.step_tokens(streaming=False), 2048)
        self.assertEqual(pacer.step_tokens(streaming=True), 512)
        pacer.record_prefill(1_000, 1.0)
        self.assertEqual(pacer.step_tokens(streaming=True), 128)
        self.assertEqual(pacer.step_tokens(streaming=False), 960)
        for _ in range(50):
            pacer.record_prefill(300, 30.0)
        self.assertEqual(pacer.step_tokens(streaming=True), 64)
        for _ in range(50):
            pacer.record_prefill(100_000, 1.0)
        self.assertEqual(pacer.step_tokens(streaming=False), 2048)

    def test_streams_are_owed_decode_time_after_each_slice(self):
        pacer = PrefillPacer(decode_share=0.5)
        long = prompts(9_000)
        self.assertFalse(pacer.decode_only(long))
        pacer.record_prefill(512, 0.2)
        self.assertTrue(pacer.decode_only(long))
        pacer.record_decode(0.15)
        self.assertTrue(pacer.decode_only(long))
        pacer.record_decode(0.06)
        self.assertFalse(pacer.decode_only(long))

    def test_tiny_prompts_do_not_distort_the_speed_estimate(self):
        pacer = self.pacer(1_000)
        pacer.record_prefill(3, 0.05)
        self.assertEqual(pacer.step_tokens(streaming=False), 960)

    def test_the_prompt_with_the_least_left_goes_first(self):
        turn = self.pacer().next_turn(prompts(9_000, 1_500, 4_000), streaming=True)
        self.assertEqual(turn, ([1], 1_024))

    def test_a_long_prompt_that_waited_gets_its_turn(self):
        waiting = [PromptState(0, 9_000, 5.0), PromptState(1, 1_500, 0.0)]
        self.assertEqual(self.pacer().next_turn(waiting, streaming=True).uids, [0])

    def test_short_prompts_go_together_before_a_long_one(self):
        pacer = self.pacer()
        # They are not held back by the time owed to streaming replies.
        self.assertTrue(pacer.decode_only(prompts(9_000)))
        self.assertFalse(pacer.decode_only(prompts(9_000, 37)))
        # Only their own length is read, not the slice a long prompt would get.
        self.assertEqual(
            pacer.next_turn(prompts(9_000, 37, 50), streaming=True), ([1, 2], 50)
        )

    def test_a_flood_of_short_prompts_leaves_turns_for_a_long_one(self):
        pacer = self.pacer()
        turns = [
            pacer.next_turn(prompts(9_000, 37, 50), streaming=True).uids for _ in range(8)
        ]
        self.assertEqual(turns, [[1, 2]] * 3 + [[0]] + [[1, 2]] * 3 + [[0]])

    def test_quick_starts_borrow_only_a_little_from_streaming_replies(self):
        pacer = PrefillPacer(decode_share=0.5)
        pacer.record_prefill(512, 0.2)
        self.assertFalse(pacer.decode_only(prompts(9_000, 37)))
        pacer.record_prefill(512, 0.2)
        self.assertTrue(pacer.decode_only(prompts(9_000, 37)))

    def test_short_prompts_read_together_fit_the_budget(self):
        turn = self.pacer().next_turn(prompts(*[250] * 9), streaming=True)
        self.assertEqual(turn, ([0, 1, 2, 3], 250))

    def test_an_answer_that_can_start_does_not_wait_for_a_long_read(self):
        pacer = self.pacer()
        self.assertFalse(pacer.decode_only(prompts(8_950, 0)))
        self.assertEqual(pacer.next_turn(prompts(8_950, 0), streaming=True), ([1], 0))
        self.assertEqual(pacer.next_turn(prompts(40, 0, 38), streaming=True), ([1, 2, 0], 40))


class Detokenizer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_segment = ""

    def add_token(self, token):
        self.last_segment = chr(token)

    def finalize(self):
        self.last_segment = ""


class Tokenizer:
    eos_token_id = 0

    @property
    def detokenizer(self):
        return Detokenizer()


class Service:
    def __init__(self):
        self.model = object()
        self.configured = []
        self.tokenizer = Tokenizer()

    def encode(self, text):
        return tuple(ord(character) for character in text)

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)

    def configure_native_prompt_cache(self, **settings):
        self.configured.append(settings)


class FakeAccelerator:
    def __init__(self):
        self.service = Service()
        self.context_texts = ()
        self.calls = []

    def generate(self, prompt, **options):
        self.calls.append((prompt, options, threading.current_thread().name))
        return "exclusive", {}


class BatchedAcceleratorTests(unittest.TestCase):
    def accelerator(self, backend=CountingBackend):
        accelerator = BatchedAccelerator(
            FakeAccelerator, max_batch=4, worker_name="worker", backend_factory=backend
        )
        self.addCleanup(accelerator.close)
        return accelerator

    def test_text_and_metrics_come_from_the_shared_batch(self):
        accelerator = self.accelerator()
        pieces = []
        text, stats = accelerator.generate("A", max_tokens=3, on_text=pieces.append)
        self.assertEqual(text, "BCD")
        self.assertEqual("".join(pieces), "BCD")
        self.assertEqual(stats.generated_tokens, 3)
        self.assertEqual(stats.prompt_tokens, 1)

    def test_stop_strings_end_generation_early(self):
        accelerator = self.accelerator()
        backend = accelerator.engine.backend
        text, _ = accelerator.generate_chat(
            [{"role": "user", "content": "@"}], max_tokens=1_000_000, stop_strings=["Z"]
        )
        self.assertEqual(text, "VWXY")
        deadline = time.monotonic() + 5
        while not backend.removed and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(backend.removed, [0])

    def test_context_and_seeded_sampling_run_exclusively(self):
        accelerator = self.accelerator()
        settings = PromptCacheSettings(enabled=True, namespace="tenant:a")
        accelerator.generate("A", context="draft", prompt_cache=settings)
        accelerator.generate("A", generation_options={"seed": 1, "temperature": 0.5})
        calls = accelerator._accelerator.calls
        self.assertEqual([call[2] for call in calls], ["worker", "worker"])
        self.assertEqual(accelerator.service.configured[0]["namespace"], "tenant:a")

    def test_embeddings_run_on_the_model_thread(self):
        accelerator = self.accelerator()
        threads = []

        def embed(texts):
            threads.append(threading.current_thread().name)
            return [[float(len(text))] for text in texts]

        accelerator.service.embed = embed
        self.assertEqual(accelerator.embed(["a", "bcd"]), [[1.0], [3.0]])
        self.assertEqual(threads, ["worker", "worker"])

    def test_a_temporary_last_message_moves_the_saved_prompt_before_it(self):
        accelerator = self.accelerator()
        messages = [{"role": "user", "content": "abcde"}]
        usual = PromptCacheSettings().tail_tokens
        for options, expected in (
            ({}, usual),
            ({"temporary_last_message": True}, usual + 5),
        ):
            settings = batch_request_options(accelerator, options, None, messages=messages)
            self.assertEqual(settings["prompt_cache"].tail_tokens, expected)

    def test_vision_models_count_a_temporary_message_with_their_processor(self):
        def batch_info():
            return {}

        tokenizer = SimpleNamespace(encode=lambda text: [1, 2, 3])
        messages = [{"role": "user", "content": "héllo"}]
        usual = PromptCacheSettings().tail_tokens
        for values, expected in (
            ({"processor": SimpleNamespace(tokenizer=tokenizer)}, 3),
            ({"processor": tokenizer}, 3),
            ({}, 6),
        ):
            settings = batch_request_options(
                SimpleNamespace(batch_info=batch_info, **values),
                {"temporary_last_message": True},
                None,
                messages=messages,
            )
            self.assertEqual(settings["prompt_cache"].tail_tokens, usual + expected)

    def test_models_that_cannot_batch_still_serve_one_at_a_time(self):
        def unsupported(service, *, max_batch):
            raise ValueError("cache does not support batching")

        accelerator = self.accelerator(unsupported)
        self.assertEqual(accelerator.concurrency, 1)
        self.assertEqual(accelerator.generate("A")[0], "exclusive")


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "MLX is not installed")
class SharedBatchOptionsTests(unittest.TestCase):
    def engine(self):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        class AlwaysFive:
            layers = (None,)

            def make_cache(self):
                return [KVCache()]

            def __call__(self, inputs, cache=None):
                values = inputs[:, None, :, None].astype(mx.float32)
                cache[0].update_and_fetch(values, values)
                return mx.broadcast_to(5.0 - mx.abs(mx.arange(16) - 5.0), (*inputs.shape, 16))

        engine = BatchEngine(max_batch=4)
        self.addCleanup(engine.close)
        tokenizer = SimpleNamespace(encode=lambda text: [ord(item) % 16 for item in text])
        service = SimpleNamespace(model=AlwaysFive(), tokenizer=tokenizer)
        self.assertTrue(engine.enable(MLXBatchBackend, service), engine.disabled_reason)

        def tokens(count=4, **options):
            request = BatchRequest((1, 2), count, generation_options=options)
            return [item.token for item in engine.stream(request)]

        return engine, tokens

    def test_penalties_reach_requests_that_follow_plain_ones(self):
        _, tokens = self.engine()
        self.assertEqual(tokens(), [5, 5, 5, 5])
        self.assertEqual(len(set(tokens(presence_penalty=9.0))), 4)

    def test_penalties_and_plain_requests_share_a_batch(self):
        _, tokens = self.engine()
        with ThreadPoolExecutor(6) as pool:
            penalties = [9.0, None, None, 9.0, None, None]
            results = list(pool.map(lambda value: tokens(8, presence_penalty=value), penalties))
        for penalty, result in zip(penalties, results):
            self.assertEqual(len(set(result)), 8 if penalty else 1)

    def test_a_penalty_still_knows_what_was_written_before_a_gpu_failure(self):
        engine, tokens = self.engine()
        step, calls = engine.backend.step, []

        def failing():
            calls.append(None)
            if len(calls) == 4:
                raise RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory")
            return step()

        expected = tokens(8, presence_penalty=9.0)
        engine.backend.step = failing
        self.assertEqual(tokens(8, presence_penalty=9.0), expected)
        self.assertGreater(len(calls), 8)


class ReplicaCapacityTests(unittest.TestCase):
    def test_capacity_admits_several_requests_and_balances_replicas(self):
        pool = ReplicaPool(["a", "b"], capacity=2, max_queue=0)
        leases = [pool.acquire() for _ in range(4)]
        self.assertEqual(sorted(lease.index for lease in leases), [0, 0, 1, 1])
        self.assertEqual(leases[0].index + leases[1].index, 1)
        snapshot = pool.snapshot()
        self.assertEqual((snapshot["capacity"], snapshot["active_requests"]), (4, 4))
        for lease in leases:
            pool.release(lease.index)
        self.assertTrue(pool.is_idle())
        with self.assertRaises(RuntimeError):
            pool.release(0)


if __name__ == "__main__":
    unittest.main()
