import importlib.util
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from machboost import cli, models
from machboost.batching import BatchEngine, BatchRequest, MLXBatchBackend, PromptCacheSettings
from machboost.draft_catalog import FileDraftCatalog, draft_pair_for
from machboost.drafting import GuessPlanner, SoloDrafting
from machboost.server import RuntimeManager

VOCABULARY = 97


class GuessPlannerTests(unittest.TestCase):
    def test_guesses_grow_with_hits_and_stop_after_misses(self):
        planner = GuessPlanner([10.0, 11.0, 12.0, 13.0])
        self.assertEqual(planner.count(), 3)
        for _ in range(200):
            planner.record_round(3, 0, 13.0)
        self.assertEqual(planner.count(), 0)
        planner.retry()
        self.assertEqual(planner.count(), 3)

    def test_expensive_rounds_are_never_used(self):
        self.assertEqual(GuessPlanner([10.0, 20.0, 30.0]).count(), 0)

    def test_speed_measured_during_a_reply_replaces_the_first_estimate(self):
        planner = GuessPlanner([10.0, 11.0, 12.0])
        for _ in range(60):
            planner.record_round(1, 1, 30.0)
        self.assertEqual(planner.count(), 0)
        planner.reset()
        self.assertGreater(planner.count(), 0)

    def test_guesses_after_a_miss_do_not_count_as_misses(self):
        one, four = GuessPlanner([10.0, 11.0]), GuessPlanner([10.0, 11.0, 12.0, 13.0, 14.0])
        one.record_round(1, 0, 11.0)
        four.record_round(4, 0, 14.0)
        self.assertEqual(one.hit_rate, four.hit_rate)


class DraftCatalogTests(unittest.TestCase):
    def test_pairs_fit_quantized_copies_but_not_other_models(self):
        pair = draft_pair_for("lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit")
        self.assertEqual(pair.repository, "google/gemma-4-26B-A4B-it-assistant")
        self.assertEqual(pair.license, "Apache-2.0")
        for other in (pair.repository, "someone/gemma-4-26b-a4b-it-4bit", "mlx-community/gemma-4-31b-it-4bit"):
            self.assertIsNone(draft_pair_for(other))

    def test_every_shipped_architecture_has_a_loader(self):
        from machboost.adapters.mlx_vlm import DRAFT_LOADERS

        for pair in FileDraftCatalog().pairs():
            self.assertIn(pair.model_type, DRAFT_LOADERS)

    def test_a_catalog_file_is_plain_data(self):
        row = {
            "repository": "a/draft", "targets": ["a/big-*"], "model_type": "x",
            "download_size_gb": 1.0, "license": "MIT", "source": "https://example.com",
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.json"
            path.write_text(json.dumps({"draft_models": [row]}))
            self.assertEqual(draft_pair_for("a/BIG-4bit", FileDraftCatalog(path)).repository, "a/draft")


class SpeedAddonTests(unittest.TestCase):
    TARGET = "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
    ADDON = "google/gemma-4-26B-A4B-it-assistant"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name).resolve()
        patcher = patch("machboost.models.default_hf_cache_dirs", return_value=[self.cache])
        patcher.start()
        self.addCleanup(patcher.stop)

    def download(self, repository):
        snapshot = self.cache / f"models--{repository.replace('/', '--')}" / "snapshots" / "1"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text('{"model_type": "gemma4"}')
        (snapshot / "model.safetensors").write_bytes(b"0" * 10)

    def test_catalog_offers_the_addon_and_notices_the_download(self):
        self.download(self.TARGET)
        rows = {row["name"]: row for row in models.catalog_rows()}
        self.assertEqual(rows[self.TARGET]["speed_addon"]["repository"], self.ADDON)
        self.assertFalse(rows[self.TARGET]["speed_addon"]["cached"])
        self.assertEqual([name for name, row in rows.items() if "speed_addon" in row], [self.TARGET])
        self.download(self.ADDON)
        rows = {row["name"]: row for row in models.catalog_rows()}
        self.assertTrue(rows[self.TARGET]["speed_addon"]["cached"])
        self.assertNotIn(self.ADDON, rows)

    def test_addon_passes_the_check_made_before_downloads(self):
        with patch("machboost.models.backend_available", return_value=True):
            self.assertTrue(models.preflight_model(self.ADDON)["supported"])
        with patch("machboost.models.backend_available", return_value=False):
            self.assertFalse(models.preflight_model(self.ADDON)["supported"])

    def test_deleting_the_last_model_also_removes_its_addon(self):
        other = "mlx-community/gemma-4-26b-a4b-it-8bit"
        for repository in (self.TARGET, other, self.ADDON):
            self.download(repository)
        manager = RuntimeManager()
        manager.delete_model_weights(other)
        self.assertIsNotNone(models.cached_repo_path(self.ADDON))
        manager.delete_model_weights(self.TARGET)
        self.assertIsNone(models.cached_repo_path(self.ADDON))

    def test_command_line_downloads_and_describes_the_addon(self):
        client = Mock()
        client.pull.return_value = {"path": "/models/x"}
        for flags, expected in (([], [self.TARGET]), (["--speed-addon"], [self.TARGET, self.ADDON])):
            client.pull.reset_mock()
            args = cli.build_parser().parse_args(["pull", self.TARGET, *flags])
            output = io.StringIO()
            with patch("machboost.cli.connect_resident", return_value=client):
                self.assertEqual(cli.run_pull(args, output_stream=output), 0)
            self.assertEqual([call.args[0] for call in client.pull.call_args_list], expected)
            self.assertIn("speed" if flags else "--speed-addon", output.getvalue())
        args = cli.build_parser().parse_args(["pull", "a/b", "--speed-addon"])
        self.assertEqual(cli.run_pull(args, error_stream=io.StringIO()), 2)
        self.assertEqual(cli.drafting_summary({"active": False, "reason": "no gain"}), "off (no gain)")
        self.assertIn("50% of 4", cli.drafting_summary({
            "active": True, "guessed_tokens": 4, "acceptance": 0.5, "tokens_per_second": 90.0,
        }))


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "MLX is not installed")
class DraftedDecodingTests(unittest.TestCase):
    """Drafted and normal decoding through the real batch generator.

    The next token depends on every token in the cache, so one token too many or
    too few after a rejected guess changes all later output.
    """

    def setUp(self):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        test, self.now = self, 0.0

        class SumModel:
            layers = (None,)

            def make_cache(self):
                return [KVCache()]

            def __call__(self, inputs, cache=None):
                test.now += 9 + inputs.shape[1]
                values = inputs[:, None, :, None].astype(mx.float32)
                seen, _ = cache[0].update_and_fetch(values, values)
                totals = mx.cumsum(seen[:, 0, :, 0], axis=1)[:, -inputs.shape[1] :]
                chosen = (totals * 7 + 3) % VOCABULARY
                return 9.0 * (mx.arange(VOCABULARY) == chosen[..., None]).astype(mx.float32)

        class HalfRightDraft:
            """Right about the first guess, then wrong every other time."""

            def __init__(self, model):
                self.model, self.rounds, self.ended = model, 0, 0

            def begin(self, caches):
                self.caches = [cache.extract(0) for cache in caches]

            def propose(self, token, count):
                cache = self.caches[0]
                total = float(cache.keys[..., : cache.offset, :].sum().item()) + token
                guesses = []
                for _ in range(count):
                    guesses.append(int((total * 7 + 3) % VOCABULARY))
                    total += guesses[-1]
                self.rounds += 1
                if self.rounds % 2:
                    guesses[-1] = (guesses[-1] + 1) % VOCABULARY
                return mx.array([guesses])

            def evaluate(self, tokens):
                self.evaluated = tokens.shape[1]
                return self.model(tokens, cache=self.caches)

            def keep(self, count):
                self.caches[0].trim(self.evaluated - count)

            def end(self):
                self.ended += 1
                caches, self.caches = self.caches, []
                return caches

        self.mx = mx
        self.tokenizer = SimpleNamespace(encode=lambda text: [ord(item) % VOCABULARY for item in text])
        self.model = SumModel()
        self.draft = HalfRightDraft(self.model)

    def engine(self, *, drafting):
        engine = BatchEngine(max_batch=4)
        self.addCleanup(engine.close)
        service = SimpleNamespace(model=self.model, tokenizer=self.tokenizer)
        self.assertTrue(engine.enable(MLXBatchBackend, service), engine.disabled_reason)
        if drafting:
            engine.backend._drafting = SoloDrafting(
                self.draft, GuessPlanner([10.0, 11.0, 12.0, 13.0]), clock=lambda: self.now
            )
        return engine

    def tokens(self, engine, request, **options):
        return [(item.token, item.finish_reason) for item in engine.stream(request, **options)]

    def expected(self, request):
        return self.tokens(self.engine(drafting=False), request)

    def test_output_is_identical_for_many_prompts_and_lengths(self):
        plain, drafted = self.engine(drafting=False), self.engine(drafting=True)
        for length in range(1, 24):
            for limit in (1, 2, 3, 7, 40):
                request = BatchRequest(tuple(range(1, length + 1)), limit)
                self.assertEqual(self.tokens(drafted, request), self.tokens(plain, request))
        info = drafted.snapshot()["drafting"]
        self.assertTrue(info["active"])
        self.assertGreater(info["accepted_tokens"], 0)
        self.assertGreater(info["guessed_tokens"], info["accepted_tokens"])

    def test_stop_tokens_end_the_reply_wherever_they_appear(self):
        free = [token for token, _ in self.expected(BatchRequest((5, 6), 30))]
        for stop in dict.fromkeys(free):
            request = BatchRequest((5, 6), 30, stop_tokens=(stop,))
            self.assertEqual(self.tokens(self.engine(drafting=True), request), self.expected(request))

    def test_penalties_and_sampling_options_still_apply(self):
        request = BatchRequest((5, 6, 7), 30, generation_options={"presence_penalty": 20.0})
        plain = self.expected(request)
        self.assertEqual(self.tokens(self.engine(drafting=True), request), plain)
        self.assertNotEqual(plain, self.expected(BatchRequest((5, 6, 7), 30)))

    def test_a_second_request_takes_over_mid_reply_without_changing_either(self):
        first, second = BatchRequest((1, 2, 3), 60), BatchRequest((9, 8), 25)
        engine = self.engine(drafting=True)
        stream = engine.stream(first)
        started = [next(stream) for _ in range(9)]
        outputs = {}
        other = threading.Thread(target=lambda: outputs.update(second=self.tokens(engine, second)))
        other.start()
        rest = list(stream)
        other.join(10)
        self.assertEqual([(i.token, i.finish_reason) for i in [*started, *rest]], self.expected(first))
        self.assertEqual(outputs["second"], self.expected(second))

    def test_follow_up_reuses_the_cache_left_by_a_drafted_reply(self):
        settings = PromptCacheSettings(enabled=True)
        engine = self.engine(drafting=True)
        prompt = tuple(range(1, 20))
        reply = [token for token, _ in self.tokens(engine, BatchRequest(prompt, 12, prompt_cache=settings))]
        follow_up = (*prompt, *reply, 4, 5)
        events = list(engine.stream(BatchRequest(follow_up, 12, prompt_cache=settings)))
        self.assertGreaterEqual(events[0].cached_prompt_tokens, len(prompt) + len(reply) - 1)
        self.assertEqual(
            [(item.token, item.finish_reason) for item in events],
            self.expected(BatchRequest(follow_up, 12)),
        )

    def test_cancelling_releases_the_draft_and_the_next_reply_is_correct(self):
        engine = self.engine(drafting=True)
        stream = engine.stream(BatchRequest((1, 2), 10_000))
        for _ in range(10):
            next(stream)
        stream.close()
        request = BatchRequest((3, 4), 20)
        self.assertEqual(self.tokens(engine, request), self.expected(request))
        self.assertGreaterEqual(self.draft.ended, 1)

    def test_useless_guesses_fall_back_to_normal_steps(self):
        self.draft.propose = lambda token, count: self.mx.array([[0] * count])
        engine = self.engine(drafting=True)
        request = BatchRequest((1, 2, 3), 400)
        self.assertEqual(self.tokens(engine, request), self.expected(request))
        self.assertLess(engine.snapshot()["drafting"]["rounds"], 200)

    def test_a_failure_while_guessing_turns_it_off_for_later_replies(self):
        engine = self.engine(drafting=True)
        self.draft.propose = Mock(side_effect=RuntimeError("out of memory"))
        request = BatchRequest((1, 2, 3), 40)
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.tokens(engine, request)
        self.assertEqual(self.tokens(engine, request), self.expected(request))
        self.assertEqual(
            engine.snapshot()["drafting"],
            {"active": False, "reason": "it failed during a reply", "error": "out of memory"},
        )

    def test_a_draft_that_cannot_load_or_help_leaves_the_model_working(self):
        engine = self.engine(drafting=False)

        def broken():
            raise OSError("weights are incomplete")

        self.assertFalse(engine.call(engine.backend.enable_drafting, broken))
        self.assertEqual(
            engine.snapshot()["drafting"],
            {"active": False, "reason": "it could not be loaded", "error": "weights are incomplete"},
        )
        self.draft.evaluate = lambda tokens: (_ for _ in ()).throw(RuntimeError("bad shapes"))
        self.assertFalse(engine.call(engine.backend.enable_drafting, lambda: self.draft))
        request = BatchRequest((1, 2, 3), 20)
        self.assertEqual(self.tokens(engine, request), self.expected(request))


if __name__ == "__main__":
    unittest.main()
