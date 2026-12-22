from __future__ import annotations

import json
import time
import unittest

from machboost.tool_calls import ToolAwareTextStream, extract_tool_calls


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "line": {"type": "integer"},
                    "options": {"type": "object"},
                },
            },
        },
    },
    {"type": "function", "function": {"name": "ping", "parameters": {}}},
]
READ = [("read_file", {"path": "a.py"})]

# label: (model output, visible text, calls)
FORMATS = {
    "hermes": (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>',
        "",
        READ,
    ),
    "hermes parallel": (
        'Both. <tool_call>{"name":"read_file","arguments":{"path":"a.py"}}</tool_call>\n'
        '<tool_call>{"name":"ping","arguments":{}}</tool_call>',
        "Both.",
        [*READ, ("ping", {})],
    ),
    "hermes without a closing tag": (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}',
        "",
        READ,
    ),
    "hermes with an extra brace": (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}}\n</tool_call>',
        "",
        READ,
    ),
    "hermes with a missing brace": (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}</tool_call>',
        "",
        READ,
    ),
    "hermes with a raw newline": (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a\nb"}}</tool_call>',
        "",
        [("read_file", {"path": "a\nb"})],
    ),
    "hermes argument containing the closing tag": (
        '<tool_call>{"name":"read_file","arguments":{"path":"x </tool_call> y"}}</tool_call>',
        "",
        [("read_file", {"path": "x </tool_call> y"})],
    ),
    "qwen coder": (
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
        "<parameter=line>\n3\n</parameter>\n</function>\n</tool_call>",
        "",
        [("read_file", {"path": "a.py", "line": 3})],
    ),
    "qwen coder without the opening tag": (
        "Reading.\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
        "</function>\n</tool_call>",
        "Reading.",
        READ,
    ),
    "qwen coder value containing closing tags": (
        "<tool_call><function=read_file><parameter=path>\na </parameter> </tool_call>\n"
        "</parameter></function></tool_call>",
        "",
        [("read_file", {"path": "a </parameter> </tool_call>"})],
    ),
    "glm": (
        "<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>a.py</arg_value>\n"
        "<arg_key>line</arg_key>\n<arg_value>3</arg_value>\n</tool_call>",
        "",
        [("read_file", {"path": "a.py", "line": 3})],
    ),
    "glm without arguments": ("<tool_call>ping\n</tool_call>", "", [("ping", {})]),
    "gemma": (
        'I will look. <|tool_call>call:read_file{path:<|"|>a.py<|"|>,'
        "options:{deep:[1,{x:true}]}}<tool_call|>",
        "I will look.",
        [("read_file", {"path": "a.py", "options": {"deep": [1, {"x": True}]}})],
    ),
    "gemma value containing the closing tag": (
        '<|tool_call>call:read_file{path:<|"|>x } <tool_call|> y<|"|>}<tool_call|>',
        "",
        [("read_file", {"path": "x } <tool_call|> y"})],
    ),
    "llama json": ('{"name": "read_file", "parameters": {"path": "a.py"}}', "", READ),
    "llama several": (
        '{"name":"ping","parameters":{}}; {"name":"read_file","parameters":{"path":"a.py"}}',
        "",
        [("ping", {}), *READ],
    ),
    "llama python tag": (
        '<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}',
        "",
        READ,
    ),
    "llama pythonic": (
        '[read_file(path="a.py", line=3), ping()]',
        "",
        [("read_file", {"path": "a.py", "line": 3}), ("ping", {})],
    ),
    "mistral list": (
        '[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "a.py"}}]',
        "",
        READ,
    ),
    "mistral named": (
        '[TOOL_CALLS]ping[ARGS]{}[TOOL_CALLS]read_file[ARGS]{"path": "a.py"}',
        "",
        [("ping", {}), *READ],
    ),
    "harmony": (
        "<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>"
        '{"path":"a.py"}<|call|>',
        "",
        READ,
    ),
    "harmony recipient before channel": (
        " to=functions.read_file<|channel|>commentary json<|message|>"
        '{"path":"a.py"}',
        "",
        READ,
    ),
    "minimax": (
        '<minimax:tool_call>\n<invoke name="read_file">\n<parameter name="path">a.py'
        "</parameter>\n</invoke>\n</minimax:tool_call>",
        "",
        READ,
    ),
    "fenced after an introduction": (
        'Sure:\n```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```',
        'Sure:\n```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```',
        READ,
    ),
    "tag discussed before a call": (
        'The <tool_call> tag starts one. <tool_call>{"name":"ping","arguments":{}}</tool_call>',
        "The <tool_call> tag starts one.",
        [("ping", {})],
    ),
}
# These are answers or damaged calls: every character must reach the reader.
TEXT = {
    "truncated hermes": '<tool_call>{"name": "read_file", "arguments": {"path": "a',
    "invalid hermes": "<tool_call>{name: read_file}</tool_call>",
    "truncated qwen coder": "<tool_call>\n<function=read_file>\n<parameter=path>\na",
    "truncated gemma": '<|tool_call>call:read_file{path:<|"|>a',
    "truncated mistral": '[TOOL_CALLS]read_file[ARGS]{"path":',
    "truncated harmony": '<|channel|>commentary to=functions.read_file<|message|>{"path":',
    "tag in prose": "Wrap it in <tool_call> and </tool_call> tags.",
    "json answer with a name": '{"name":"Ada","age":3}',
    "json naming an unknown tool": '{"name":"Ada","arguments":{}}',
    "markdown link": "[docs](https://example.com) explain it",
    "code": "if a < b: x[0] = <div> <|other|>",
    "word starting like a role": "to be or not to be",
}


def summary(calls):
    return [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in calls
    ]


class ToolCallFormatTests(unittest.TestCase):
    def test_every_supported_format_is_parsed(self):
        for label, (raw, visible, expected) in FORMATS.items():
            with self.subTest(label):
                content, calls = extract_tool_calls(raw, TOOLS)
                self.assertEqual(content, visible)
                self.assertEqual(summary(calls), expected)

    def test_unparseable_calls_and_ordinary_answers_stay_visible(self):
        for label, raw in TEXT.items():
            with self.subTest(label):
                self.assertEqual(extract_tool_calls(raw, TOOLS), (raw, []))

    def test_streaming_matches_the_complete_result_at_every_chunk_size(self):
        fixtures = [row[0] for row in FORMATS.values()] + list(TEXT.values())
        for raw in fixtures:
            content, calls = extract_tool_calls(raw, TOOLS)
            for size in range(1, 30):
                with self.subTest(raw=raw, size=size):
                    emitted = []
                    stream = ToolAwareTextStream(emitted.append, tools=TOOLS)
                    for offset in range(0, len(raw), size):
                        stream.feed(raw[offset : offset + size])
                    self.assertTrue(content.startswith("".join(emitted)))
                    stream.finish()
                    self.assertEqual("".join(emitted), content)
                    self.assertEqual(summary(stream.calls), summary(calls))

    def test_long_arguments_stream_without_repeated_parsing(self):
        raw = "<tool_call>%s</tool_call>" % json.dumps(
            {"name": "read_file", "arguments": {"path": "line\n" * 30_000}}
        )
        stream = ToolAwareTextStream(lambda _: None, tools=TOOLS)
        started = time.perf_counter()
        for offset in range(0, len(raw), 4):
            stream.feed(raw[offset : offset + 4])
        self.assertEqual(len(stream.calls), 1)
        self.assertLess(time.perf_counter() - started, 5.0)


if __name__ == "__main__":
    unittest.main()
