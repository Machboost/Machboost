"""Lanes with a real model: nobody may get the answer to someone else's question."""

import importlib.util
import threading
import unittest
from types import SimpleNamespace

from machboost.batching import (
    BatchEngine,
    BatchRequest,
    FinishedRow,
    MLXBatchBackend,
    PromptCacheSettings,
)

HAS_MLX = all(importlib.util.find_spec(name) for name in ("mlx", "mlx_lm"))
VOCABULARY = 256


def tiny_service():
    """A model with random weights: its replies depend on every token of the prompt."""
    import mlx.core as mx
    from mlx_lm.models import llama

    mx.random.seed(7)
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=VOCABULARY,
        )
    )
    mx.eval(model.parameters())
    tokenizer = SimpleNamespace(encode=lambda text: [ord(letter) % VOCABULARY for letter in text])
    return SimpleNamespace(model=model, tokenizer=tokenizer)


def prompt(seed, length):
    return tuple((seed * 31 + index * index * 7) % VOCABULARY for index in range(length))


@unittest.skipUnless(HAS_MLX, "MLX is not installed")
class FinishedRowTests(unittest.TestCase):
    """A finished conversation must be cut out exactly as mlx-lm would do it."""

    def layer(self, single, lengths):
        import mlx.core as mx

        rows = []
        for row, length in enumerate(lengths):
            cache = single()
            values = mx.arange(length, dtype=mx.float32).reshape(1, 1, length, 1) + 100 * row
            cache.update_and_fetch(values, -values)
            rows.append(cache)
        return rows[0].merge(rows)

    def test_both_kinds_of_memory_match_the_original(self):
        import mlx.core as mx
        from mlx_lm.models.cache import BatchKVCache, KVCache, RotatingKVCache

        for single in (KVCache, lambda: RotatingKVCache(max_size=8, keep=0)):
            layer = self.layer(single, (3, 6, 5))
            for index in range(3):
                expected = layer.extract(index)
                row = FinishedRow(
                    [layer], index, mx=mx, plain_layer=BatchKVCache, row_layer=KVCache
                )
                # What the batch does next: it drops the finished row.
                rest = self.layer(single, (3, 6, 5))
                rest.filter([other for other in range(3) if other != index])
                (actual,) = row.extract()
                self.assertEqual(type(actual), type(expected))
                self.assertEqual(int(actual.offset), int(expected.offset))
                self.assertTrue(mx.array_equal(actual.keys, expected.keys))
                self.assertTrue(mx.array_equal(actual.values, expected.values))

    def test_the_row_survives_when_the_batch_moves_on(self):
        import mlx.core as mx
        from mlx_lm.models.cache import BatchKVCache, KVCache

        layer = self.layer(KVCache, (3, 6, 5))
        expected = layer.extract(1)
        mx.eval(expected.state)
        row = FinishedRow([layer], 1, mx=mx, plain_layer=BatchKVCache, row_layer=KVCache)
        layer.filter([0, 2])
        layer.update_and_fetch(mx.zeros((2, 1, 1, 1)), mx.zeros((2, 1, 1, 1)))
        (actual,) = row.extract()
        self.assertTrue(mx.array_equal(actual.keys, expected.keys))

    def test_the_row_survives_when_its_place_is_written_over(self):
        import mlx.core as mx
        from mlx_lm.models.cache import BatchKVCache, KVCache

        layer = self.layer(KVCache, (3, 6, 5))
        expected = layer.extract(1)
        mx.eval(expected.state)
        row = FinishedRow([layer], 1, mx=mx, plain_layer=BatchKVCache, row_layer=KVCache)
        FinishedRow.send([row])
        # The batch keeps the row, writes the next token, and seats a newcomer there.
        layer.update_and_fetch(mx.ones((3, 1, 1, 1)), mx.ones((3, 1, 1, 1)))
        layer.keys[1:2] = mx.full(layer.keys[1:2].shape, 7.0)
        layer.values[1:2] = mx.full(layer.values[1:2].shape, 7.0)
        mx.eval(layer.keys, layer.values)
        (actual,) = row.extract()
        self.assertEqual(int(actual.offset), int(expected.offset))
        self.assertTrue(mx.array_equal(actual.keys, expected.keys))
        self.assertTrue(mx.array_equal(actual.values, expected.values))


@unittest.skipUnless(HAS_MLX, "MLX is not installed")
class MixedLengthTests(unittest.TestCase):
    LENGTHS = (900, 12, 700, 30, 1_500, 9, 600, 45, 14, 2_000, 520, 21)

    def setUp(self):
        self.engine = BatchEngine(max_batch=16)
        self.addCleanup(self.engine.close)
        service = self.engine.call(tiny_service)
        self.assertTrue(
            self.engine.enable(MLXBatchBackend, service), self.engine.disabled_reason
        )
        self.requests = [
            BatchRequest(prompt(seed, length), 16, (), {}, PromptCacheSettings(enabled=bool(seed % 2)))
            for seed, length in enumerate(self.LENGTHS)
        ]

    def ask(self, request):
        return [event.token for event in self.engine.stream(request)]

    def ask_together(self, requests):
        replies = [None] * len(requests)

        def run(index):
            replies[index] = self.ask(requests[index])

        threads = [threading.Thread(target=run, args=(index,)) for index in range(len(requests))]
        # Hold the engine, so that all of them really arrive in one step.
        gate = threading.Event()
        self.engine.submit(gate.wait, 10)
        for thread in threads:
            thread.start()
        while self.engine._inbox.qsize() < len(requests):
            threading.Event().wait(0.005)
        gate.set()
        for thread in threads:
            thread.join(60)
        return replies

    def test_everyone_gets_the_answer_to_their_own_prompt(self):
        alone = [self.ask(request) for request in self.requests]
        self.assertEqual(len({tuple(reply) for reply in alone}), len(alone))
        for _ in range(2):
            self.assertEqual(self.ask_together(self.requests), alone)

    def test_people_who_leave_do_not_shift_the_others(self):
        alone = [self.ask(request) for request in self.requests]
        leaving = self.engine.stream(BatchRequest(prompt(99, 1_800), 400))
        next(iter(leaving))
        stopper = threading.Timer(0.05, leaving.close)
        stopper.start()
        self.assertEqual(self.ask_together(self.requests), alone)
        stopper.join()

    def test_the_quick_start_changes_no_reply(self):
        backend = self.engine.backend
        self.assertTrue(backend._single_pass, "the model should pass the start-up check")
        quick = self.ask_together(self.requests)

        def start_the_usual_way():
            backend._single_pass = False
            backend.reset()

        self.engine.call(start_the_usual_way)
        self.assertEqual(self.ask_together(self.requests), quick)

    def test_replies_that_take_over_the_rows_of_ended_ones_are_unchanged(self):
        """People come and go: each next request starts while the others are writing."""
        lengths = (30, 12, 45, 9, 21, 14, 38, 17, 26, 11, 33, 19)
        requests = [
            BatchRequest(
                prompt(seed + 50, length),
                8 + 5 * (seed % 6),
                (),
                {},
                PromptCacheSettings(enabled=bool(seed % 2)),
            )
            for seed, length in enumerate(lengths)
        ]
        alone = [self.ask(request) for request in requests]
        seats = []
        slots = self.engine.backend._row_slots
        seat = slots.seat
        slots.seat = lambda batch, rows, newcomer: (seats.append(list(rows)), seat(batch, rows, newcomer))
        # A long reply keeps the lane open, so the others find rows to take over.
        staying = self.engine.stream(BatchRequest(prompt(98, 60), 400))
        next(iter(staying))
        replies = [None] * len(requests)

        def person(first):
            for index in range(first, len(requests), 4):
                replies[index] = self.ask(requests[index])

        people = [threading.Thread(target=person, args=(first,)) for first in range(4)]
        for thread in people:
            thread.start()
        for thread in people:
            thread.join(60)
        staying.close()
        self.assertEqual(replies, alone)
        self.assertTrue(seats, "no reply took over the row of an ended one")

    def test_they_really_share_the_engine(self):
        self.ask_together(self.requests)
        self.assertGreater(self.engine.snapshot()["peak_batch"], 8)


if __name__ == "__main__":
    unittest.main()
