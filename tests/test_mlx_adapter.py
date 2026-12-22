import importlib.util
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from machboost import machboost
from machboost.adapters import MLXCausalLMService
from machboost.adapters.mlx import _patch_gemma4_sanitize


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeMX:
    int32 = int

    @staticmethod
    def array(values, dtype=None):
        return values

    @staticmethod
    def eval(*values):
        return None

    @staticmethod
    def argmax(row):
        return Scalar(max(range(len(row)), key=lambda index: row[index]))


class TinyMLXModel:
    def __init__(self, target_tokens, prompt_len):
        self.target_tokens = tuple(target_tokens)
        self.prompt_len = prompt_len
        self.vocab_size = max(self.target_tokens + (0,)) + 8

    def __call__(self, input_ids):
        rows = []
        seqlen = len(input_ids[0])
        for pos in range(seqlen):
            target_offset = pos - self.prompt_len + 1
            token = 0
            if 0 <= target_offset < len(self.target_tokens):
                token = self.target_tokens[target_offset]
            row = [0.0] * self.vocab_size
            row[token] = 10.0
            rows.append(row)
        return [rows]


class FakeCache:
    def __init__(self):
        self.tokens = []
        self.trims = []

    @property
    def state(self):
        return tuple(self.tokens)

    def trim(self, n):
        self.trims.append(n)
        if n > 0:
            del self.tokens[-n:]


class CloneableFakeCache:
    def __init__(self, tokens=None):
        self.tokens = list(tokens or [])

    @property
    def state(self):
        return list(self.tokens)

    @property
    def meta_state(self):
        return None

    @classmethod
    def from_state(cls, state, meta_state):
        return cls(state)


class CachedTinyMLXModel(TinyMLXModel):
    layers = [object()]

    def __init__(self, target_tokens, prompt_len):
        super().__init__(target_tokens, prompt_len)
        self.inputs = []

    def __call__(self, input_ids, cache=None):
        tokens = list(input_ids[0])
        self.inputs.append(tuple(tokens))
        offset = len(cache[0].tokens) if cache is not None else 0
        if cache is not None:
            cache[0].tokens.extend(tokens)

        rows = []
        for pos in range(len(tokens)):
            absolute_pos = offset + pos
            target_offset = absolute_pos - self.prompt_len + 1
            token = 0
            if 0 <= target_offset < len(self.target_tokens):
                token = self.target_tokens[target_offset]
            row = [0.0] * self.vocab_size
            row[token] = 10.0
            rows.append(row)
        return [rows]


def cache_service(target, prompt_len):
    return MLXCausalLMService(
        CachedTinyMLXModel(target, prompt_len=prompt_len),
        mx_module=FakeMX,
        cache_factory=lambda model: [FakeCache()],
        cache_trimmer=lambda cache, n: cache[0].trim(n),
        cache_can_trim=lambda cache: True,
    )


def cloneable_cache_service(target, prompt_len):
    return MLXCausalLMService(
        CachedTinyMLXModel(target, prompt_len=prompt_len),
        mx_module=FakeMX,
        cache_factory=lambda model: [CloneableFakeCache()],
        cache_can_trim=lambda cache: False,
    )


class RepositoryCodeTests(unittest.TestCase):
    def load(self, repository, **environment):
        calls = []
        utils = ModuleType("mlx_lm.utils")
        utils.load = lambda name, **options: calls.append(options) or (SimpleNamespace(), None)
        modules = {"mlx_lm": ModuleType("mlx_lm"), "mlx_lm.utils": utils}
        with (
            patch.dict("sys.modules", modules),
            patch.dict("os.environ", {"MACHBOOST_TRUSTED_REPOS": "", **environment}),
            patch("machboost.adapters.mlx._patch_gemma4_sanitize"),
        ):
            MLXCausalLMService.from_pretrained(repository)
        return calls[0]["model_config"]

    def test_repository_python_is_disabled_unless_trusted(self):
        self.assertEqual(self.load("owner/repo"), {"model_file": None})
        self.assertIsNone(self.load("owner/repo", MACHBOOST_TRUSTED_REPOS="owner/repo"))


class EmbeddingTest(unittest.TestCase):
    def embed(self, model):
        mlx = ModuleType("mlx")
        mlx.core = ModuleType("mlx.core")
        with patch.dict("sys.modules", {"mlx": mlx, "mlx.core": mlx.core}):
            mlx.core.array = lambda values: values
            tokenizer = SimpleNamespace(encode=lambda text, **_: [1, 2])
            return MLXCausalLMService(model, tokenizer).embed(["text"])

    def test_models_without_hidden_states_are_refused(self):
        with self.assertRaisesRegex(ValueError, "does not expose hidden states"):
            self.embed(SimpleNamespace(embed_tokens=lambda _tokens: None))

    def test_token_scores_are_not_returned_as_embeddings(self):
        scores = SimpleNamespace(ndim=3, shape=(1, 2, 64))
        model = SimpleNamespace(
            args=SimpleNamespace(vocab_size=64), model=lambda _tokens: scores
        )
        with self.assertRaisesRegex(ValueError, "token scores instead of hidden states"):
            self.embed(model)

    @unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "MLX is not installed")
    def test_embeddings_depend_on_word_order(self):
        import mlx.core as mx
        from mlx_lm.models import llama

        with mx.stream(mx.cpu):
            model = llama.Model(
                llama.ModelArgs(
                    model_type="llama", hidden_size=32, num_hidden_layers=2,
                    intermediate_size=64, num_attention_heads=4, rms_norm_eps=1e-5,
                    vocab_size=64,
                )
            )
            tokenizer = SimpleNamespace(encode=lambda text, **_: [ord(c) % 60 for c in text])
            first, second = MLXCausalLMService(model, tokenizer).embed(["ab cd", "cd ab"])
        self.assertAlmostEqual(sum(value * value for value in first), 1.0, places=4)
        self.assertLess(sum(a * b for a, b in zip(first, second)), 0.999)


class MLXAdapterTest(unittest.TestCase):
    def test_next_token_uses_last_logits(self):
        service = MLXCausalLMService(TinyMLXModel((1, 2, 3), prompt_len=3), mx_module=FakeMX)

        self.assertEqual(service.next_token((100, 101, 102)), 1)
        self.assertEqual(service.forward_calls, 1)

    def test_verify_accepts_candidate_in_single_forward(self):
        service = MLXCausalLMService(TinyMLXModel((1, 2, 3, 4), prompt_len=3), mx_module=FakeMX)

        accepted, residual = service.verify((100, 101, 102), (1, 2, 3))

        self.assertEqual(accepted, 3)
        self.assertIsNone(residual)
        self.assertEqual(service.forward_calls, 1)

    def test_verify_returns_residual_on_mismatch(self):
        service = MLXCausalLMService(TinyMLXModel((1, 2, 3), prompt_len=3), mx_module=FakeMX)

        accepted, residual = service.verify((100, 101, 102), (1, 99))

        self.assertEqual(accepted, 1)
        self.assertEqual(residual, 2)

    def test_margin_can_reject_low_confidence_candidate(self):
        service = MLXCausalLMService(
            TinyMLXModel((1, 2, 3), prompt_len=3),
            mx_module=FakeMX,
            min_verify_margin=20.0,
        )

        accepted, residual = service.verify((100, 101, 102), (1, 2))

        self.assertEqual(accepted, 0)
        self.assertEqual(residual, 1)

    def test_machboost_with_mlx_adapter_reduces_target_forwards(self):
        prompt = (100, 101, 102)
        target = (1, 2, 3, 4, 5, 6, 7, 8)
        service = MLXCausalLMService(TinyMLXModel(target, prompt_len=len(prompt)), mx_module=FakeMX)
        boosted = machboost(service, corpus_tokens=prompt + target, ngram=3, max_draft_tokens=4)

        generated, stats = boosted.generate(prompt, max_tokens=len(target))

        self.assertEqual(generated, target)
        self.assertEqual(service.forward_calls, 2)
        self.assertEqual(stats.target_calls, 2)
        self.assertEqual(stats.accepted_draft_tokens, len(target) - 1)
        self.assertGreaterEqual(stats.estimated_speedup, 4.0)

    def test_cached_next_token_extends_existing_cache(self):
        prompt = (100, 101, 102)
        service = cache_service((1, 2, 3), prompt_len=len(prompt))

        self.assertEqual(service.next_token(prompt), 1)
        self.assertEqual(service.next_token(prompt + (1,)), 2)
        self.assertEqual(service.next_token(prompt + (1, 2)), 3)

        self.assertEqual(service.forward_calls, 4)
        self.assertEqual(service.model.inputs, [prompt[:-1], prompt[-1:], (1,), (2,)])

    def test_generate_tokens_streams_with_cache(self):
        prompt = (100, 101, 102)
        service = cache_service((1, 2, 3, 4), prompt_len=len(prompt))
        chunks = []

        generated = service.generate_tokens(prompt, max_tokens=4, on_tokens=chunks.append)

        self.assertEqual(generated, (1, 2, 3, 4))
        self.assertEqual(tuple(token for chunk in chunks for token in chunk), generated)
        self.assertEqual(service.model.inputs, [prompt[:-1], prompt[-1:], (1,), (2,), (3,)])

    def test_generate_tokens_uses_native_mlx_stream(self):
        observed = {}
        mlx_lm = ModuleType("mlx_lm")

        def stream_generate(model, tokenizer, prompt, *, max_tokens):
            observed.update(model=model, tokenizer=tokenizer, prompt=prompt, max_tokens=max_tokens)
            for token in (1, 2, 99):
                yield SimpleNamespace(token=token)

        mlx_lm.stream_generate = stream_generate
        model = object()
        tokenizer = object()
        service = MLXCausalLMService(model, tokenizer)
        chunks = []

        with patch.dict("sys.modules", {"mlx_lm": mlx_lm}):
            generated = service.generate_tokens(
                (100, 101, 102),
                max_tokens=4,
                stop_tokens=(99,),
                on_tokens=chunks.append,
            )

        self.assertEqual(generated, (1, 2))
        self.assertEqual(chunks, [(1,), (2,)])
        self.assertEqual(service.forward_calls, 2)
        self.assertEqual(observed["model"], model)
        self.assertEqual(observed["tokenizer"], tokenizer)
        self.assertEqual(observed["prompt"], [100, 101, 102])
        self.assertEqual(observed["max_tokens"], 4)

    def test_native_mlx_stream_applies_sampling_and_penalty_options(self):
        observed = {}
        mlx_lm = ModuleType("mlx_lm")
        sample_utils = ModuleType("mlx_lm.sample_utils")
        sampler = object()
        processors = [object()]

        def make_sampler(**kwargs):
            observed["sampler_options"] = kwargs
            return sampler

        def make_logits_processors(**kwargs):
            observed["processor_options"] = kwargs
            return processors

        def stream_generate(model, tokenizer, prompt, **kwargs):
            observed["stream_options"] = kwargs
            yield SimpleNamespace(token=1, text="one")

        sample_utils.make_sampler = make_sampler
        sample_utils.make_logits_processors = make_logits_processors
        mlx_lm.stream_generate = stream_generate
        service = MLXCausalLMService(object(), object())

        with patch.dict(
            "sys.modules",
            {"mlx_lm": mlx_lm, "mlx_lm.sample_utils": sample_utils},
        ):
            service.generate_tokens(
                (100,),
                max_tokens=2,
                generation_options={
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 20,
                    "min_p": 0.1,
                    "repeat_penalty": 1.1,
                    "repeat_last_n": 32,
                    "presence_penalty": 0.2,
                    "frequency_penalty": 0.3,
                },
            )

        self.assertEqual(observed["sampler_options"]["temp"], 0.7)
        self.assertEqual(observed["sampler_options"]["top_k"], 20)
        self.assertEqual(observed["processor_options"]["repetition_penalty"], 1.1)
        self.assertIs(observed["stream_options"]["sampler"], sampler)
        self.assertIs(observed["stream_options"]["logits_processors"], processors)

    def test_native_mlx_stream_can_forward_predecoded_text(self):
        mlx_lm = ModuleType("mlx_lm")

        def stream_generate(model, tokenizer, prompt, *, max_tokens):
            yield SimpleNamespace(token=1, text="hello ")
            yield SimpleNamespace(token=2, text="world")
            yield SimpleNamespace(token=99, text="!", finish_reason="stop")

        mlx_lm.stream_generate = stream_generate
        service = MLXCausalLMService(object(), object())
        token_chunks = []
        text_chunks = []

        with patch.dict("sys.modules", {"mlx_lm": mlx_lm}):
            generated = service.generate_tokens(
                (100,),
                max_tokens=3,
                stop_tokens=(99,),
                on_tokens=token_chunks.append,
                on_text=text_chunks.append,
            )

        self.assertEqual(generated, (1, 2))
        self.assertEqual(text_chunks, ["hello ", "world", "!"])
        self.assertEqual(token_chunks, [])
        self.assertTrue(service.supports_native_text_streaming)

    def test_a_stop_token_unknown_to_mlx_is_not_streamed_as_text(self):
        mlx_lm = ModuleType("mlx_lm")
        mlx_lm.stream_generate = lambda *_args, **_options: iter(
            [
                SimpleNamespace(token=1, text="done", finish_reason=None),
                SimpleNamespace(token=99, text="<eos>", finish_reason=None),
            ]
        )
        chunks = []
        with patch.dict("sys.modules", {"mlx_lm": mlx_lm}):
            MLXCausalLMService(object(), object()).generate_tokens(
                (100,), max_tokens=5, stop_tokens=(99,), on_text=chunks.append
            )
        self.assertEqual(chunks, ["done"])

    def test_native_mlx_stream_records_backend_timings(self):
        mlx_lm = ModuleType("mlx_lm")

        def stream_generate(model, tokenizer, prompt, *, max_tokens):
            yield SimpleNamespace(
                token=1,
                text="hello",
                prompt_tokens=10,
                prompt_tps=50.0,
                generation_tokens=1,
                generation_tps=20.0,
            )
            yield SimpleNamespace(
                token=2,
                text=" world",
                prompt_tokens=10,
                prompt_tps=50.0,
                generation_tokens=2,
                generation_tps=20.0,
            )

        mlx_lm.stream_generate = stream_generate
        service = MLXCausalLMService(object(), object())

        with (
            patch.dict("sys.modules", {"mlx_lm": mlx_lm}),
            patch(
                "machboost.adapters.mlx.time.perf_counter",
                side_effect=[10.0, 10.2, 10.5],
            ),
        ):
            service.generate_tokens((100,), max_tokens=2)

        self.assertEqual(service.last_native_metrics["prompt_tokens"], 10)
        self.assertAlmostEqual(
            service.last_native_metrics["prompt_eval_seconds"], 0.2
        )
        self.assertAlmostEqual(
            service.last_native_metrics["generation_seconds"], 0.1
        )
        self.assertAlmostEqual(
            service.last_native_metrics["time_to_first_token_seconds"], 0.2
        )

    def test_native_mlx_stream_reuses_longest_cached_prompt_prefix(self):
        mlx_lm = ModuleType("mlx_lm")
        models_module = ModuleType("mlx_lm.models")
        cache_module = ModuleType("mlx_lm.models.cache")
        observed_prompts = []

        class FakePromptCache:
            nbytes = 64

        class FakeLRUPromptCache:
            def __init__(self, max_size, max_bytes):
                self.entries = []

            def fetch_nearest_cache(self, model, tokens):
                if not self.entries:
                    return None, tokens
                previous_tokens, cache = self.entries[-1]
                common = 0
                for left, right in zip(previous_tokens, tokens):
                    if left != right:
                        break
                    common += 1
                return cache, tokens[common:]

            def insert_cache(self, model, tokens, prompt_cache):
                self.entries.append((list(tokens), prompt_cache))

        def make_prompt_cache(model):
            return [FakePromptCache()]

        def stream_generate(
            model,
            tokenizer,
            prompt,
            *,
            max_tokens,
            prompt_cache,
        ):
            observed_prompts.append(list(prompt))
            for index, token in enumerate((1, 2), start=1):
                yield SimpleNamespace(
                    token=token,
                    text=str(token),
                    prompt_tokens=len(prompt),
                    prompt_tps=100.0,
                    generation_tokens=index,
                    generation_tps=50.0,
                )

        mlx_lm.stream_generate = stream_generate
        cache_module.LRUPromptCache = FakeLRUPromptCache
        cache_module.make_prompt_cache = make_prompt_cache
        service = MLXCausalLMService(
            object(),
            object(),
            native_prompt_cache_size=8,
        )

        with patch.dict(
            "sys.modules",
            {
                "mlx_lm": mlx_lm,
                "mlx_lm.models": models_module,
                "mlx_lm.models.cache": cache_module,
            },
        ):
            first = service.generate_tokens((10, 11, 12, 13), max_tokens=2)
            second = service.generate_tokens((10, 11, 12, 99), max_tokens=2)

        self.assertEqual(first, second)
        self.assertEqual(observed_prompts, [[10, 11, 12, 13], [99]])
        self.assertEqual(service.last_native_metrics["prompt_tokens"], 4)
        self.assertEqual(service.last_native_metrics["prompt_eval_tokens"], 1)
        self.assertEqual(service.last_native_metrics["cached_prompt_tokens"], 3)

    def test_rotating_cache_keeps_immutable_prefill_checkpoint_for_followups(self):
        mlx_lm = ModuleType("mlx_lm")
        cache_module = ModuleType("mlx_lm.models.cache")
        checkpoints = []
        prompts = []

        class State:
            def __init__(self):
                self.tokens = []

        class Cache:
            def __init__(self, **kwargs):
                self.entries = []

            def fetch_nearest_cache(self, model, tokens):
                import copy
                candidates = [(key, state) for namespace, key, state in self.entries
                              if namespace == model and tokens[:len(key)] == key]
                if not candidates:
                    return None, tokens
                key, state = max(candidates, key=lambda row: len(row[0]))
                return copy.deepcopy(state), tokens[len(key):]

            def insert_cache(self, model, tokens, state):
                self.entries.append((model, list(tokens), state))
                checkpoints.append((list(tokens), state))

        def stream_generate(model, tokenizer, prompt, *, max_tokens, prompt_cache, prompt_progress_callback, prefill_step_size=2048):
            prompts.append(list(prompt))
            prompt_progress_callback(0, len(prompt))
            for start in range(0, len(prompt) - 1, prefill_step_size):
                end = min(len(prompt) - 1, start + prefill_step_size)
                prompt_cache[0].tokens.extend(prompt[start:end])
                prompt_progress_callback(end, len(prompt))
            prompt_cache[0].tokens.extend(prompt[-1:])
            prompt_progress_callback(len(prompt), len(prompt))
            yield SimpleNamespace(token=90, text="answer")

        mlx_lm.stream_generate = stream_generate
        cache_module.LRUPromptCache = Cache
        cache_module.make_prompt_cache = lambda _: [State()]
        cache_module.can_trim_prompt_cache = lambda _: False
        service = MLXCausalLMService(
            object(), object(), native_prompt_cache_size=8,
            experimental_prefill_checkpoints=True,
        )
        with patch.dict("sys.modules", {"mlx_lm": mlx_lm, "mlx_lm.models.cache": cache_module}):
            service.generate_tokens((1, 2, 3, 4), max_tokens=1)
            # Generation must not mutate the independently retained checkpoint.
            self.assertEqual(checkpoints[0][0], [1, 2, 3])
            self.assertEqual(checkpoints[0][1][0].tokens, [1, 2, 3])
            service.generate_tokens((1, 2, 3, 4, 5), max_tokens=1)
            self.assertEqual(prompts, [[1, 2, 3, 4], [4, 5]])
            self.assertEqual(service.last_native_metrics["cached_prompt_tokens"], 3)
            # Progress positions are relative to the suffix, keys are absolute.
            self.assertEqual(checkpoints[2][0], [1, 2, 3, 4])
            self.assertEqual(checkpoints[2][1][0].tokens, [1, 2, 3, 4])
            service.configure_native_prompt_cache(enabled=True, namespace="different-tenant")
            service.generate_tokens((1, 2, 3, 4, 5), max_tokens=1)
            self.assertEqual(prompts[-1], [1, 2, 3, 4, 5])

            checkpoints.clear()
            service.clear_prompt_cache()
            service.generate_tokens(tuple(range(300)), max_tokens=1)
            self.assertEqual([len(key) for key, _ in checkpoints], [236, 299, 301])
            checkpoints.clear()
            service.clear_prompt_cache()
            cache_module.can_trim_prompt_cache = lambda _: True
            service.generate_tokens(tuple(range(300)), max_tokens=1)
            self.assertEqual(len(checkpoints), 1)

    def test_native_prompt_cache_can_be_disabled(self):
        observed = []
        mlx_lm = ModuleType("mlx_lm")

        def stream_generate(model, tokenizer, prompt, *, max_tokens):
            observed.append(list(prompt))
            yield SimpleNamespace(token=1, text="one")

        mlx_lm.stream_generate = stream_generate
        service = MLXCausalLMService(
            object(),
            object(),
            native_prompt_cache_size=0,
        )

        with patch.dict("sys.modules", {"mlx_lm": mlx_lm}):
            service.generate_tokens((10, 11, 12, 13), max_tokens=1)
            service.generate_tokens((10, 11, 12, 99), max_tokens=1)

        self.assertEqual(
            observed,
            [[10, 11, 12, 13], [10, 11, 12, 99]],
        )
        self.assertEqual(service.last_native_metrics["cached_prompt_tokens"], 0)

    def test_native_prompt_cache_is_opt_in_and_runtime_configurable(self):
        service = MLXCausalLMService(object(), object())
        self.assertEqual(service.native_prompt_cache_size, 0)
        self.assertFalse(service.experimental_prefill_checkpoints)

        service.configure_native_prompt_cache(
            enabled=True,
            max_size=4,
            max_bytes=1_024,
        )
        self.assertEqual(service.native_prompt_cache_size, 4)
        self.assertEqual(service.native_prompt_cache_bytes, 1_024)

        service._native_prompt_cache = object()
        service.configure_native_prompt_cache(enabled=False)
        self.assertEqual(service.native_prompt_cache_size, 0)
        self.assertEqual(service.native_prompt_cache_bytes, 0)
        self.assertIsNone(service._native_prompt_cache)

    def test_native_prompt_cache_isolated_by_namespace(self):
        mlx_lm = ModuleType("mlx_lm")
        models_module = ModuleType("mlx_lm.models")
        cache_module = ModuleType("mlx_lm.models.cache")
        observed = []

        class FakeCache:
            pass

        class FakeLRU:
            def __init__(self, **_kwargs):
                self.values = {}

            def fetch_nearest_cache(self, key, prompt):
                cached = self.values.get(key)
                if cached:
                    common = 0
                    for left, right in zip(cached[0], prompt):
                        if left != right:
                            break
                        common += 1
                    if common:
                        return cached[1], list(prompt[common:])
                return None, list(prompt)

            def insert_cache(self, key, prompt, cache):
                self.values[key] = (list(prompt), cache)

        def stream_generate(model, tokenizer, prompt, *, max_tokens, prompt_cache):
            observed.append(list(prompt))
            yield SimpleNamespace(token=1, text="one")

        mlx_lm.stream_generate = stream_generate
        cache_module.LRUPromptCache = FakeLRU
        cache_module.make_prompt_cache = lambda _model: FakeCache()
        service = MLXCausalLMService(object(), object(), native_prompt_cache_size=8)

        with patch.dict(
            "sys.modules",
            {
                "mlx_lm": mlx_lm,
                "mlx_lm.models": models_module,
                "mlx_lm.models.cache": cache_module,
            },
        ):
            service.configure_native_prompt_cache(enabled=True, namespace="alice")
            service.generate_tokens((10, 11, 12), max_tokens=1)
            service.configure_native_prompt_cache(enabled=True, namespace="bob")
            service.generate_tokens((10, 11, 99), max_tokens=1)
            service.configure_native_prompt_cache(enabled=True, namespace="alice")
            service.generate_tokens((10, 11, 12, 42), max_tokens=1)

        self.assertEqual(observed, [[10, 11, 12], [10, 11, 99], [42]])
        self.assertEqual(service.last_native_metrics["prompt_cache_namespace"], "alice")

    def test_cached_verify_commits_accepted_candidate(self):
        prompt = (100, 101, 102)
        service = cache_service((1, 2, 3, 4, 5), prompt_len=len(prompt))

        detail = service.verification(prompt, (1, 2, 3, 4))

        self.assertEqual(detail.accepted, 4)
        self.assertIsNone(detail.residual_token)
        self.assertEqual(detail.bonus_token, 5)
        self.assertEqual(service.forward_calls, 3)
        self.assertEqual(service._cache[0].tokens, list(prompt + (1, 2, 3, 4)))
        self.assertEqual(service.next_token(prompt + (1, 2, 3, 4)), 5)
        self.assertEqual(service.forward_calls, 3)

    def test_cached_verify_trims_rejected_tail(self):
        prompt = (100, 101, 102)
        service = cache_service((1, 2, 3, 4), prompt_len=len(prompt))

        accepted, residual = service.verify(prompt, (1, 99, 100))

        self.assertEqual(accepted, 1)
        self.assertEqual(residual, 2)
        self.assertEqual(service._cache[0].tokens, list(prompt + (1,)))
        self.assertEqual(service._cache[0].trims, [2])
        self.assertEqual(service.next_token(prompt + (1,)), 2)
        self.assertEqual(service.forward_calls, 3)

    def test_cached_verify_fuses_pending_continuation_with_next_draft(self):
        prompt = (100, 101, 102)
        service = cache_service((1, 2, 3, 4, 5, 6, 7, 8), prompt_len=len(prompt))

        first = service.verification(prompt, (1, 2, 3, 4))
        second = service.verification(prompt + (1, 2, 3, 4, 5), (6, 7, 8))

        self.assertEqual(first.bonus_token, 5)
        self.assertEqual(second.accepted, 3)
        self.assertEqual(service.forward_calls, 4)
        self.assertEqual(service.model.inputs, [prompt[:-1], prompt[-1:], (1, 2, 3, 4), (5, 6, 7, 8)])
        self.assertEqual(service._cache[0].tokens, list(prompt + (1, 2, 3, 4, 5, 6, 7, 8)))

    def test_continue_tokens_resumes_from_pending_verifier_token(self):
        prompt = (100, 101, 102)
        service = cache_service((1, 2, 3, 4, 5, 6, 7), prompt_len=len(prompt))
        detail = service.verification(prompt, (1, 2, 3, 4))
        observed = {}
        chunks = []
        mlx_lm = ModuleType("mlx_lm")
        generate_module = ModuleType("mlx_lm.generate")

        def generate_step(prompt_tokens, model, *, max_tokens, prompt_cache):
            observed.update(
                prompt=prompt_tokens,
                model=model,
                max_tokens=max_tokens,
                prompt_cache=prompt_cache,
            )
            for token in (6, 7, 99):
                yield token, None

        generate_module.generate_step = generate_step
        mlx_lm.generate = generate_module

        with patch.dict("sys.modules", {"mlx_lm": mlx_lm, "mlx_lm.generate": generate_module}):
            generated = service.continue_tokens(
                prompt + (1, 2, 3, 4, detail.bonus_token),
                max_tokens=4,
                stop_tokens=(99,),
                on_tokens=chunks.append,
            )

        self.assertEqual(generated, (6, 7))
        self.assertEqual(chunks, [(6,), (7,)])
        self.assertEqual(observed["prompt"], [5])
        self.assertEqual(observed["model"], service.model)
        self.assertEqual(observed["max_tokens"], 4)
        self.assertIsNone(service._cache)

    def test_cached_verify_rebuilds_non_trimmable_cache_after_rejection(self):
        prompt = (100, 101, 102)
        service = cloneable_cache_service((1, 2, 3, 4), prompt_len=len(prompt))

        accepted, residual = service.verify(prompt, (1, 99, 100))

        self.assertEqual(accepted, 1)
        self.assertEqual(residual, 2)
        self.assertEqual(service._cache[0].tokens, list(prompt + (1,)))
        self.assertEqual(service.next_token(prompt + (1,)), 2)
        self.assertEqual(service.forward_calls, 5)


class Gemma4SanitizeTests(unittest.TestCase):
    def sanitize(self, shared_layers):
        class Model:
            args = SimpleNamespace(
                num_hidden_layers=4, num_kv_shared_layers=shared_layers
            )

            def sanitize(self, weights):
                return dict(weights)

        module = ModuleType("mlx_lm.models.gemma4_text")
        module.Model = Model
        weights = {
            f"language_model.model.layers.{layer}.self_attn.{name}.weight": layer
            for layer in range(4)
            for name in ("q_proj", "k_proj", "v_proj", "k_norm")
        }
        with patch.dict("sys.modules", {"mlx_lm.models.gemma4_text": module}):
            _patch_gemma4_sanitize()
            patched = Model.sanitize
            _patch_gemma4_sanitize()
            self.assertIs(Model.sanitize, patched)
        return weights, Model().sanitize(weights)

    def test_unused_shared_layer_weights_are_dropped(self):
        weights, sanitized = self.sanitize(shared_layers=2)
        self.assertEqual(
            set(weights) - set(sanitized),
            {
                f"language_model.model.layers.{layer}.self_attn.{name}.weight"
                for layer in (2, 3)
                for name in ("k_proj", "v_proj", "k_norm")
            },
        )

    def test_models_without_shared_layers_are_unchanged(self):
        weights, sanitized = self.sanitize(shared_layers=0)
        self.assertEqual(weights, sanitized)


if __name__ == "__main__":
    unittest.main()
