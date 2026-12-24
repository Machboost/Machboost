import unittest

from machboost.ollama_compat import (
    JSONFenceFilter,
    apply_generate_template,
    fit_prompt,
    normalize_openai_format,
    normalize_ollama_options,
    structured_output_instruction,
    truncate_messages,
    truncate_prompt,
    validate_structured_output,
)


class WordService:
    def encode(self, text, **_kwargs):
        return tuple(text.split())

    def decode(self, tokens, **_kwargs):
        return " ".join(tokens)


def render(messages):
    return " ".join(str(message.get("content") or "") for message in messages)


class OllamaOptionTests(unittest.TestCase):
    def test_top_level_and_nested_options_are_normalized(self):
        result = normalize_ollama_options(
            {
                "num_ctx": "4096",
                "temperature": 0.5,
                "stop": "END",
                "think": "high",
                "format": "json",
                "options": {"top_p": 0.9},
            }
        )
        self.assertEqual(result["num_ctx"], 4096)
        self.assertEqual(result["stop"], ["END"])
        self.assertEqual(result["_think"], "high")
        self.assertEqual(result["_reasoning_strength"], "high")
        self.assertEqual(result["_format"], "json")

    def test_invalid_sampling_and_format_are_rejected(self):
        for payload in (
            {"num_ctx": 0},
            {"top_p": 1.5},
            {"temperature": -1},
            {"stop": ["ok", 3]},
            {"format": "yaml"},
            {"think": 3},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                normalize_ollama_options(payload)

    def test_null_options_are_treated_as_omitted(self):
        result = normalize_ollama_options(
            {
                "num_ctx": None,
                "options": {"num_predict": 128, "top_k": None},
            }
        )

        self.assertEqual(result, {"num_predict": 128})


class ContextWindowTests(unittest.TestCase):
    def setUp(self):
        self.service = WordService()

    def test_prompt_left_truncation_respects_num_keep(self):
        prompt, removed = truncate_prompt(
            self.service,
            "one two three four five six seven eight",
            num_ctx=7,
            max_tokens=2,
            num_keep=2,
        )
        self.assertEqual(prompt, "one two six seven eight")
        self.assertEqual(removed, 3)

    def test_prompt_can_fail_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "prompt is too long: 8 tokens"):
            truncate_prompt(
                self.service,
                "one two three four five six seven eight",
                num_ctx=7,
                max_tokens=2,
                truncate=False,
            )

    def test_a_long_chat_is_not_read_again_for_every_dropped_message(self):
        encoded = []
        service = WordService()
        encode, service.encode = service.encode, lambda text: encoded.append(text) or encode(text)
        chat = [{"role": "system", "content": "rule"}] + [
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"turn {index} words"}
            for index in range(201)
        ]
        messages, removed = truncate_messages(
            service, chat, render=render, num_ctx=60, max_tokens=10
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["content"], "turn 200 words")
        self.assertLessEqual(len(encode(render(messages))), 50)
        self.assertGreater(removed, 0)
        whole = [text for text in encoded if len(text.split()) > 20]
        self.assertLessEqual(len(whole), 5)

    def test_clients_cannot_set_what_belongs_to_the_server(self):
        options = normalize_ollama_options(
            {"options": {"_tenant_key": "other", "_prompt_cache_namespace": "x", "top_k": 5}}
        )
        self.assertEqual(options, {"top_k": 5})

    def test_chat_drops_oldest_turns_and_keeps_system_and_latest(self):
        messages, removed = truncate_messages(
            self.service,
            [
                {"role": "system", "content": "system rule"},
                {"role": "user", "content": "old question words"},
                {"role": "assistant", "content": "old answer words"},
                {"role": "user", "content": "latest question"},
            ],
            render=render,
            num_ctx=7,
            max_tokens=2,
        )
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        self.assertEqual(messages[-1]["content"], "latest question")
        self.assertGreater(removed, 0)

    def test_dropping_a_call_also_drops_its_result(self):
        messages = [
            {"role": "user", "content": "one two"},
            {"role": "assistant", "content": "calling"},
            {"role": "tool", "content": "result"},
            {"role": "user", "content": "next"},
        ]
        kept, _ = truncate_messages(
            WordService(),
            messages,
            render=lambda rows: " ".join(row["content"] for row in rows),
            num_ctx=3,
            max_tokens=1,
        )
        self.assertEqual([row["role"] for row in kept], ["user"])

    def test_an_uncapped_answer_keeps_part_of_the_window(self):
        words = " ".join(str(index) for index in range(50))
        prompt, limit, dropped = fit_prompt(WordService(), words, num_ctx=40, max_tokens=-1)
        self.assertEqual((len(prompt.split()), limit, dropped), (30, 10, 20))

    def test_system_content_that_exceeds_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "system messages"):
            truncate_messages(
                self.service,
                [{"role": "system", "content": "one two three four five"}],
                render=render,
                num_ctx=3,
                max_tokens=1,
            )


class TemplateAndFormatTests(unittest.TestCase):
    def test_generate_template_replaces_ollama_placeholders(self):
        result = apply_generate_template(
            "hello",
            {"_system": "be brief", "_template": "S={{ .System }} P={{ .Prompt }} A={{ .Response }}"},
        )
        self.assertEqual(result, "S=be brief P=hello A=")

    def test_json_schema_instruction_and_validation(self):
        schema = {
            "type": "object",
            "required": ["answer"],
            "properties": {"answer": {"type": "string"}},
        }
        instruction = structured_output_instruction(schema)
        value = validate_structured_output('{"answer":"yes"}', schema)

        self.assertIn("JSON Schema", instruction)
        self.assertEqual(value, {"answer": "yes"})
        with self.assertRaisesRegex(ValueError, "missing answer"):
            validate_structured_output("{}", schema)
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            validate_structured_output("not-json", "json")

    def test_schema_validation_covers_unions_enums_and_references(self):
        schema = {
            "$defs": {"unit": {"enum": ["C", "F"]}},
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "unit": {"$ref": "#/$defs/unit"},
                "value": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "label": {"type": ["string", "null"]},
            },
        }
        validate_structured_output('{"unit":"C","value":null,"label":null}', schema)
        for text in ('{"unit":"K"}', '{"value":"warm"}', '{"label":1}', '{"extra":1}'):
            with self.subTest(text), self.assertRaisesRegex(ValueError, "does not match schema"):
                validate_structured_output(text, schema)

    def test_json_fences_are_removed_at_every_chunk_size(self):
        for text, expected in (
            ('```json\n{"a": "`x`"}\n```', '{"a": "`x`"}'),
            ("```\n[1]\n```\n", "[1]"),
            ('{"a": "```"}', '{"a": "```"}'),
        ):
            for size in range(1, len(text) + 1):
                with self.subTest(text=text, size=size):
                    fence = JSONFenceFilter()
                    output = "".join(
                        fence.feed(text[at : at + size]) for at in range(0, len(text), size)
                    )
                    self.assertEqual(output + fence.feed("", final=True), expected)

    def test_openai_chat_and_responses_formats_share_schema_normalization(self):
        schema = {
            "type": "object",
            "required": ["answer"],
            "properties": {"answer": {"type": "string"}},
        }

        self.assertEqual(
            normalize_openai_format({"response_format": {"type": "json_object"}}),
            "json",
        )
        self.assertEqual(
            normalize_openai_format(
                {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "answer", "schema": schema},
                    }
                }
            ),
            schema,
        )
        self.assertEqual(
            normalize_openai_format(
                {"text": {"format": {"type": "json_schema", "schema": schema}}}
            ),
            schema,
        )
        with self.assertRaisesRegex(ValueError, "requires a schema"):
            normalize_openai_format(
                {"response_format": {"type": "json_schema", "json_schema": {}}}
            )


if __name__ == "__main__":
    unittest.main()
