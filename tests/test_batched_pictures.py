"""Replies to pictures that share a batch with other replies."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from machboost.batched_pictures import PicturePrompt, picture_key, picture_prompt
from machboost.batching import (
    BatchEngine,
    BatchRequest,
    BatchToken,
    MLXBatchBackend,
    PromptCacheSettings,
)

PICTURE = 9


class Ids(list):
    def flatten(self):
        return self

    def tolist(self):
        return list(self)


class PicturePromptTests(unittest.TestCase):
    def prompt(self, *tokens):
        model = SimpleNamespace(config=SimpleNamespace(image_token_id=PICTURE, video_token_id=None))
        return picture_prompt(model, {"input_ids": Ids(tokens)})

    def test_the_text_starts_after_the_last_picture(self) -> None:
        prompt = self.prompt(1, PICTURE, PICTURE, 2, PICTURE, 3, 4)
        self.assertEqual((prompt.text_start, len(prompt.tokens)), (5, 7))
        self.assertIsNone(self.prompt(1, 2, 3))
        # There would be no text for the batch to go on from.
        self.assertIsNone(self.prompt(1, PICTURE))

    def test_what_a_next_turn_repeats_is_read_with_the_pictures(self) -> None:
        prompt = PicturePrompt(tuple(range(100)), 20, lambda count: [])
        self.assertEqual(prompt.split(30), 70)
        self.assertEqual(prompt.split(95), 20)
        self.assertEqual(prompt.split(0), 99)

    def test_pictures_are_told_apart_by_what_they_show(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            one, two, same = (Path(folder) / name for name in ("1.png", "2.png", "3.png"))
            one.write_bytes(b"cat")
            two.write_bytes(b"dog")
            same.write_bytes(b"cat")
            self.assertEqual(picture_key([str(one)]), picture_key([str(same)]))
            self.assertNotEqual(picture_key([str(one)]), picture_key([str(two)]))
            self.assertNotEqual(picture_key([str(one), str(two)]), picture_key([str(two), str(one)]))


class TurnsBackend:
    """Notes what happens in which order."""

    def __init__(self):
        self.notes, self.left = [], {}

    def insert(self, request):
        uid = len(self.notes)
        self.notes.append("picture" if request.picture else "text")
        self.left[uid] = request.max_tokens
        return uid

    def step(self):
        self.notes.append("step")
        time.sleep(0.002)
        result = []
        for uid in list(self.left):
            self.left[uid] -= 1
            result.append((uid, BatchToken(1, None if self.left[uid] else "length")))
            if not self.left[uid]:
                del self.left[uid]
        return result

    def has_room(self):
        return True

    def recoverable(self, error):
        return False

    def remove(self, uids):
        for uid in uids:
            self.left.pop(uid, None)

    def reset(self):
        pass

    idle = trim = close = reset


class TurnTakingTests(unittest.TestCase):
    def test_running_replies_get_a_step_between_pictures(self) -> None:
        engine = BatchEngine(max_batch=8)
        backend = engine.backend = TurnsBackend()
        self.addCleanup(engine.close)
        running = engine.stream(BatchRequest((1,), 400))
        next(running)
        picture = PicturePrompt((PICTURE, 1), 1, lambda count: [])
        threads = [
            threading.Thread(target=lambda: list(engine.stream(BatchRequest((PICTURE, 1), 3, picture=picture))))
            for _ in range(5)
        ]
        prepared = [engine.submit(backend.notes.append, "prepare") for _ in range(5)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        for item in prepared:
            item.result(5)
        running.close()
        self.assertEqual((backend.notes.count("picture"), backend.notes.count("prepare")), (5, 5))
        # Between two steps, one picture is prepared and one is read at most.
        for turn in " ".join(backend.notes).split("step"):
            self.assertLessEqual(max(turn.count("picture"), turn.count("prepare")), 1, backend.notes)


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "MLX is not installed")
class SharedMemoryTests(unittest.TestCase):
    def test_a_picture_is_read_once_and_never_taken_for_another(self) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        class Adds:
            """Each token is the sum of everything read so far, modulo 16."""

            layers = (None,)

            def make_cache(self):
                return [KVCache()]

            def __call__(self, inputs, cache=None):
                values = inputs[:, None, :, None].astype(mx.float32)
                keys, _ = cache[0].update_and_fetch(values, values)
                total = mx.cumsum(keys[:, 0, :, 0], axis=1)[:, -inputs.shape[1]:]
                return -mx.abs(mx.arange(16) - (total % 16)[..., None])

        model = Adds()
        engine = BatchEngine(max_batch=4)
        self.addCleanup(engine.close)
        service = SimpleNamespace(model=model, tokenizer=SimpleNamespace(encode=lambda text: [1, 2, 3]))
        self.assertTrue(engine.enable(MLXBatchBackend, service), engine.disabled_reason)
        reads = []

        def ask(shown, *text, others=()):
            tokens = (1, PICTURE, *text)

            def read(count):
                reads.append(shown)
                cache = model.make_cache()
                model(mx.array([[1, shown, *text][:count]]), cache=cache)
                return cache

            request = BatchRequest(
                tokens, 3, picture=PicturePrompt(tokens, 2, read),
                prompt_cache=PromptCacheSettings(enabled=True, namespace=f"picture {shown}"),
            )
            return [item.token for item in engine.stream(request)]

        def expected(*seen):
            seen, written = list(seen), []
            for _ in range(3):
                written.append(sum(seen) % 16)
                seen.append(written[-1])
            return written

        self.assertEqual(ask(5, 2, 3), expected(1, 5, 2, 3))
        self.assertEqual(ask(7, 2, 3), expected(1, 7, 2, 3))
        self.assertEqual(ask(5, 2, 4), expected(1, 5, 2, 4))
        self.assertEqual(reads, [5, 7])


if __name__ == "__main__":
    unittest.main()
