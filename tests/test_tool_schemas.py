from __future__ import annotations

import json
import unittest

from machboost.tool_schemas import DETAIL_LEVELS, fit_tools, plain_schema


def tool(name: str, description: str = "", **schema) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema},
    }


class PlainSchemaTests(unittest.TestCase):
    def plain(self, schema):
        return plain_schema(schema, field_chars=100)

    def test_references_and_unions_are_written_out(self) -> None:
        schema = {
            "$schema": "x",
            "$defs": {"Slot": {"type": "object", "title": "S", "properties": {"day": {"type": "string"}}}},
            "properties": {
                "slot": {"$ref": "#/$defs/Slot", "description": "When"},
                "guests": {"anyOf": [{"type": "null"}, {"type": "integer"}], "default": None},
                "note": {"type": ["string", "null"], "maxLength": 5},
                "tags": {"type": "array", "items": {"$ref": "#/$defs/Slot"}},
                "both": {"allOf": [{"type": "object"}, {"required": ["a"]}]},
            },
            "required": ["slot"],
        }
        day = {"day": {"type": "string"}}
        self.assertEqual(self.plain(schema), {
            "properties": {
                "slot": {"type": "object", "properties": day, "description": "When"},
                "guests": {"type": "integer"},
                "note": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "object", "properties": day}},
                "both": {"type": "object", "required": ["a"]},
            },
            "required": ["slot"],
        })

    def test_recursive_and_broken_schemas_end(self) -> None:
        node = {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}
        self.plain({"$defs": {"Node": node}, "properties": {"list": {"$ref": "#/$defs/Node"}}})
        for schema in (None, True, {"$ref": "#/$defs/Missing"}, {"$ref": "https://x"}, {"$ref": "#"}):
            with self.subTest(schema=schema):
                self.assertEqual(self.plain(schema), {})
        loop = {"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"}
        self.assertIsInstance(self.plain(loop), dict)


class FitTests(unittest.TestCase):
    def test_few_tools_keep_their_words_and_many_keep_names_and_types(self) -> None:
        field = {"type": "string", "description": "word " * 40}
        tools = [
            tool(f"tool_{index}", "text " * 100, properties={"a": field}, required=["a"])
            for index in range(60)
        ]
        few, many = fit_tools(tools[:2], 16_000), fit_tools(tools, 16_000)
        self.assertEqual(few[0]["function"]["description"], ("text " * 100).strip())
        self.assertLessEqual(len(json.dumps(many)), 16_000)
        self.assertEqual(len(many), 60)
        self.assertEqual(
            many[0]["function"]["parameters"],
            {"properties": {"a": {"type": "string"}}, "required": ["a"], "type": "object"},
        )
        self.assertLessEqual(len(many[0]["function"]["description"]), DETAIL_LEVELS[-2][0])

    def test_a_tool_without_a_schema_takes_no_arguments(self) -> None:
        (only,) = fit_tools([tool("ping")], 1_000)
        self.assertEqual(only["function"]["parameters"], {"type": "object", "properties": {}})


if __name__ == "__main__":
    unittest.main()
