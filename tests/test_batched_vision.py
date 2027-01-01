import unittest
from types import SimpleNamespace

from machboost.batched_vision import LanguageModelView, stream_text_rows
from machboost.batching import BatchToken, PromptCacheSettings


class Detokenizer:
    last_segment = ""

    def add_token(self, token):
        self.last_segment = chr(token)

    def finalize(self):
        self.last_segment = "!"


class Tokenizer:
    chat_template = "template"
    stopping_criteria = SimpleNamespace(eos_token_ids={1})

    def encode(self, text, add_special_tokens=True):
        return ([99] if add_special_tokens else []) + [ord(item) for item in text]


class Engine:
    def __init__(self, tokens):
        self.tokens = tokens
        self.requests = []

    def stream(self, request, *, cancel_event=None):
        self.requests.append(request)
        yield from self.tokens


class StreamTextRowsTests(unittest.TestCase):
    def rows(self, tokens, *, model_type="gemma4", **options):
        engine = Engine(tokens)
        rows = list(
            stream_text_rows(
                engine,
                SimpleNamespace(config=SimpleNamespace(model_type=model_type)),
                Tokenizer(),
                "ab",
                max_tokens=5,
                generation_options={"temperature": 0.0},
                prompt_cache=PromptCacheSettings(enabled=True, namespace="tenant:a"),
                detokenizer=Detokenizer(),
                **options,
            )
        )
        return engine.requests[0], rows

    def test_rows_report_text_usage_and_finish_reason(self):
        request, rows = self.rows([BatchToken(65, cached_prompt_tokens=1), BatchToken(66), BatchToken(1, "stop")])
        self.assertEqual([row.text for row in rows], ["A", "B", "!"])
        self.assertEqual([row.finish_reason for row in rows], [None, None, "stop"])
        self.assertEqual((rows[-1].prompt_tokens, rows[-1].cached_tokens), (2, 1))
        self.assertEqual(request.prompt_cache.namespace, "tenant:a")
        self.assertEqual(request.stop_tokens, (1,))

    def test_length_limit_flushes_pending_text(self):
        _, rows = self.rows([BatchToken(65), BatchToken(66, "length")])
        self.assertEqual((rows[-1].text, rows[-1].finish_reason), ("!", "length"))
        self.assertEqual(rows[-1].generation_tokens, 2)

    def test_special_tokens_match_the_single_request_path(self):
        gemma, _ = self.rows([BatchToken(1, "stop")])
        other, _ = self.rows([BatchToken(1, "stop")], model_type="qwen3_5")
        self.assertEqual(gemma.prompt, (97, 98))
        self.assertEqual(other.prompt, (99, 97, 98))

    def test_thinking_budget_applies_only_when_reasoning_is_open(self):
        options = {"thinking_budget": 8, "thinking_end_token": "z"}
        opened, _ = self.rows([BatchToken(1, "stop")], thinking_start_token="a", **options)
        closed, _ = self.rows([BatchToken(1, "stop")], thinking_start_token="q", **options)
        self.assertEqual((opened.thinking_budget.limit, opened.thinking_budget.end_token), (8, ord("z")))
        self.assertIsNone(closed.thinking_budget)
        self.assertIsNone(opened.thinking_budget.start_token)


class LanguageModelViewTests(unittest.TestCase):
    def test_view_returns_logits_and_shares_cache_creation(self):
        class LanguageModel:
            layers = ()

            def __call__(self, inputs, cache=None):
                return SimpleNamespace(logits=(inputs, cache))

            def make_cache(self):
                return ["cache"]

        view = LanguageModelView(SimpleNamespace(language_model=LanguageModel()))
        self.assertEqual(view("tokens", cache="state"), ("tokens", "state"))
        self.assertEqual(view.make_cache(), ["cache"])

    def test_view_offers_everything_the_batch_asks_a_model_for(self):
        language = SimpleNamespace(layers=(), parameters=lambda: {"weight": 1})
        view = LanguageModelView(SimpleNamespace(language_model=language))
        self.assertEqual(view.parameters(), {"weight": 1})


if __name__ == "__main__":
    unittest.main()
