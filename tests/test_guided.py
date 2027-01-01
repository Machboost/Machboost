"""Replies that are kept within a JSON schema while they are written."""

from __future__ import annotations

import importlib.util
import json
import unittest
from unittest import mock

from machboost.guided import OUTPUT_FORMAT, OutputFormat, ReplyGuide, can_follow, closed_objects, guide_for
from machboost.server import format_instruction_for, structured_answer, text_generation_options

HAS_RULES = importlib.util.find_spec("llguidance") and importlib.util.find_spec("transformers")
TEXTS = {1: "<think>", 2: "hm", 3: "</think>", 4: "{", 5: "}", 6: "<|message|>", 7: "to=", 8: "user"}


class Tokens(list):
    """What a guide reads of an MLX array."""

    def reshape(self, _shape):
        return self

    def item(self):
        raise AssertionError("only the last token is read")

    def __getitem__(self, index):
        value = super().__getitem__(index)
        return type("Scalar", (), {"item": lambda _self: value})()


class Braces:
    """Allows { and then }, and nothing after."""

    def __init__(self) -> None:
        self.restart()

    def restart(self) -> None:
        self.next = [4, 5]

    def allowed(self):
        return [1 << self.next[0]]

    def accept(self, token):
        if not self.next or token != self.next[0]:
            return False
        self.next.pop(0)
        return bool(self.next)


def steps(written, **options):
    """The tokens allowed at each step of a reply, or None where anything goes."""
    guide = ReplyGuide(
        Braces(), mask=lambda _logits, words: words[0], decode=TEXTS.__getitem__, **options
    )
    seen = []
    for count in range(len(written) + 1):
        mask = guide(Tokens([99, *written[:count]]), "logits")
        seen.append(None if mask == "logits" else [bit for bit in range(32) if mask >> bit & 1])
    return seen


class ReplyGuideTests(unittest.TestCase):
    def test_an_answer_is_guided_from_its_first_token(self) -> None:
        self.assertEqual(steps([4]), [[4], [5]])

    def test_a_complete_answer_is_left_alone(self) -> None:
        self.assertEqual(steps([4, 5, 2]), [[4], [5], None, None])

    def test_a_model_may_think_first_but_only_at_the_start(self) -> None:
        self.assertEqual(steps([1, 2, 3, 4], openers=[1]), [[1, 4], None, None, [4], [5]])
        self.assertEqual(steps([4], openers=[1]), [[1, 4], [5]])

    def test_a_thought_that_the_prompt_opened_is_waited_for(self) -> None:
        self.assertEqual(steps([2, 3, 4], waits=True), [None, None, [4], [5]])

    def test_an_answer_header_of_several_tokens_is_recognized(self) -> None:
        self.assertEqual(
            steps([6, 7, 8, 6, 4], waits=True, markers=["to=user<|message|>"]),
            [None, None, None, None, [4], [5]],
        )


    def test_a_reply_goes_on_after_what_was_already_written(self) -> None:
        guide = ReplyGuide(
            Braces(), mask=lambda _logits, words: words[0], decode=TEXTS.__getitem__, openers=[1]
        )
        for _ in range(2):
            guide.restart([1, 2, 3, 4])
            self.assertEqual(guide(Tokens([99, 1, 2, 3, 4]), "logits"), 1 << 5)
        guide.restart([1, 2])
        self.assertEqual(guide(Tokens([99, 1, 2]), "logits"), "logits")
        self.assertEqual(guide(Tokens([99, 1, 2, 3]), "logits"), 1 << 4)


class FormatTests(unittest.TestCase):
    def test_only_named_properties_are_allowed_unless_the_schema_says_more(self) -> None:
        thing = {"type": "object", "properties": {"name": {"type": "string"}}}
        schema = {"properties": {"things": {"type": "array", "items": {"$ref": "#/$defs/T"}}}, "$defs": {"T": thing}}
        closed = closed_objects(schema)
        self.assertIs(closed["additionalProperties"], False)
        self.assertIs(closed["$defs"]["T"]["additionalProperties"], False)
        self.assertNotIn("additionalProperties", thing)
        open_schema = {**thing, "additionalProperties": {"type": "number"}}
        self.assertEqual(closed_objects(open_schema), open_schema)
        # Each part would otherwise forbid what the other one names.
        combined = {"allOf": [thing, {"type": "object", "properties": {"age": {"type": "integer"}}}]}
        self.assertEqual(closed_objects(combined), combined)
        self.assertEqual(closed_objects({**thing, "anyOf": [thing]}), {**thing, "anyOf": [thing]})

    def test_the_format_reaches_the_model_except_beside_tools(self) -> None:
        options = {"_format": "json", "_think": True, "temperature": 0}
        self.assertEqual(text_generation_options(options)[OUTPUT_FORMAT], OutputFormat("json", True))
        self.assertNotIn(OUTPUT_FORMAT, text_generation_options({**options, "_tools": [{}]}))
        self.assertNotIn(OUTPUT_FORMAT, text_generation_options({"temperature": 0}))

    def test_the_prompt_is_left_alone_when_the_format_is_enforced(self) -> None:
        options = {"_format": {"type": "object"}}
        with mock.patch("machboost.server.can_follow", return_value=True):
            self.assertEqual(format_instruction_for("mlx", options), "")
            self.assertEqual(format_instruction_for("mlx-vlm", options), "")
            self.assertIn("JSON Schema", format_instruction_for("hf", options))
            # A turn with tools is free to call one, so nothing enforces the format.
            self.assertIn("JSON Schema", format_instruction_for("mlx", {**options, "_tools": [{}]}))
            self.assertEqual(format_instruction_for("mlx", {}), "")
        with mock.patch("machboost.server.can_follow", return_value=False):
            self.assertIn("JSON Schema", format_instruction_for("mlx", options))

    def test_a_reply_that_was_cut_off_is_returned_as_it_is(self) -> None:
        cut = type("Stats", (), {"done_reason": "length"})()
        self.assertEqual(structured_answer('{"a": [1', {"_format": "json"}, cut), '{"a": [1')
        with self.assertRaises(ValueError):
            structured_answer('{"a": [1', {"_format": "json"})


@unittest.skipUnless(HAS_RULES, "llguidance is not installed")
class LLGuidanceTests(unittest.TestCase):
    def setUp(self) -> None:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        vocabulary = {letter: index for index, letter in enumerate(alphabet)}
        inner = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
        inner.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        inner.decoder = decoders.ByteLevel()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=inner, eos_token="<end>")
        self.end = self.tokenizer.eos_token_id

    def rules(self, schema, text):
        from machboost.guided import _GrammarRules, guide_factory

        rules = _GrammarRules(
            guide_factory(self.tokenizer)._vocabulary((self.end,)), OutputFormat(schema).grammar(), (self.end,)
        )
        for token in self.tokenizer.encode(text, add_special_tokens=False):
            self.assertTrue(rules.accept(token), text)
        words = rules.allowed()
        return {
            self.tokenizer.decode([token])
            for token in range(len(self.tokenizer))
            if words[token // 32] >> (token % 32) & 1
        }

    def test_each_step_allows_what_the_schema_allows(self) -> None:
        schema = {"type": "object", "properties": {"mood": {"enum": ["good", "bad"]}}, "required": ["mood"]}
        self.assertIn("{", self.rules(schema, ""))
        self.assertNotIn("[", self.rules(schema, ""))
        self.assertEqual(self.rules(schema, '{"mood": "'), {"g", "b"})
        after = self.rules(schema, '{"mood": "bad"')
        self.assertIn("}", after)
        self.assertNotIn(",", after)

    def test_a_model_chooses_its_own_layout(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        for text in ('{"a":1', '{ "a": 1', '{\n  "a": 1\n'):
            self.assertIn("}", self.rules(schema, text))

    def test_a_finished_object_can_only_end(self) -> None:
        for schema in ("json", {"type": "object", "properties": {"a": {"type": "integer"}}}):
            self.assertEqual(self.rules(schema, '{"a": 1}'), {"<end>"})

    def test_a_schema_that_cannot_be_followed_is_checked_afterwards(self) -> None:
        options = {OUTPUT_FORMAT: OutputFormat({"type": "nonsense"})}
        self.assertFalse(can_follow(options[OUTPUT_FORMAT]))
        self.assertTrue(can_follow(OutputFormat("json")))
        with self.assertLogs("machboost.guided", "WARNING"):
            self.assertIsNone(guide_for(self.tokenizer, options, [1], (self.end,)))
        self.assertIsNone(guide_for(self.tokenizer, {"temperature": 0}, [1], (self.end,)))


if __name__ == "__main__":
    unittest.main()
