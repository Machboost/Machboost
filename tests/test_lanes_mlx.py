"""Lanes with a real model: nobody may get the answer to someone else's question."""

import importlib.util
import threading
import unittest
from types import SimpleNamespace

from machboost.batching import BatchEngine, BatchRequest, MLXBatchBackend, PromptCacheSettings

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

    def test_they_really_share_the_engine(self):
        self.ask_together(self.requests)
        self.assertGreater(self.engine.snapshot()["peak_batch"], 8)


if __name__ == "__main__":
    unittest.main()
