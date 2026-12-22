from __future__ import annotations

import unittest
from types import SimpleNamespace

from machboost.chat_prompt import render_chat, split_parallel_calls, template_messages


def call(identifier, arguments='{"path":"a.py"}'):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": "read_file", "arguments": arguments},
    }


PARALLEL = [
    {"role": "user", "content": "read both"},
    {"role": "assistant", "content": "Reading.", "tool_calls": [call("a"), call("b")]},
    {"role": "tool", "tool_call_id": "b", "content": "B"},
    {"role": "tool", "tool_call_id": "a", "content": "A"},
]


class StrictTokenizer:
    """Fails the way real templates do when a history has the wrong shape."""

    chat_template = "strict"

    def __init__(self, *, single_calls=False, system="any", alternate=False):
        self.single_calls = single_calls
        self.system = system
        self.alternate = alternate

    def apply_chat_template(self, messages, **_kwargs):
        roles = [row["role"] for row in messages]
        for index, row in enumerate(messages):
            row["content"].startswith("<")  # Templates treat content as text.
            for item in row.get("tool_calls", ()):
                item["function"]["arguments"].items()
            if self.single_calls and len(row.get("tool_calls", ())) > 1:
                raise RuntimeError("This model only supports single tool-calls at once!")
            if row["role"] == "system" and (
                self.system == "none" or (self.system == "first" and index)
            ):
                raise RuntimeError("Unexpected system message")
        if self.alternate and any(a == b for a, b in zip(roles, roles[1:])):
            raise RuntimeError("Conversation roles must alternate")
        return "|".join(f"{row['role']}:{row['content']}" for row in messages)


def render(messages, **rules):
    return render_chat(SimpleNamespace(tokenizer=StrictTokenizer(**rules)), messages)


class ChatPromptTests(unittest.TestCase):
    def test_content_parts_and_json_arguments_are_normalized(self):
        rows = template_messages(
            [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": None, "tool_calls": [call("a")]},
            ]
        )
        self.assertEqual(rows[0]["content"], "hi")
        self.assertEqual(rows[1]["content"], "")
        self.assertEqual(
            rows[1]["tool_calls"][0]["function"]["arguments"], {"path": "a.py"}
        )

    def test_parallel_calls_are_paired_with_their_own_results(self):
        rows = split_parallel_calls(PARALLEL)
        self.assertEqual(
            [(row["role"], row["content"]) for row in rows],
            [
                ("user", "read both"),
                ("assistant", "Reading."),
                ("tool", "A"),
                ("assistant", ""),
                ("tool", "B"),
            ],
        )

    def test_history_is_reshaped_only_as_far_as_the_template_needs(self):
        late_system = [
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Reminder"},
        ]
        cases = (
            (late_system, {}, "system:Rules|user:Hi|system:Reminder"),
            (late_system, {"system": "first"}, "system:Rules\n\nReminder|user:Hi"),
            (late_system, {"system": "none"}, "user:Rules\n\nReminder\n\nHi"),
            (PARALLEL, {"single_calls": True},
             "user:read both|assistant:Reading.|tool:A|assistant:|tool:B"),
            ([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
             {"alternate": True}, "user:a\n\nb"),
        )
        for messages, rules, expected in cases:
            with self.subTest(rules):
                prompt = render(messages, **rules)
                self.assertEqual(prompt.text, expected)
                self.assertTrue(prompt.templated)

    def test_an_unusable_template_is_logged_before_falling_back(self):
        broken = SimpleNamespace(
            chat_template="broken",
            apply_chat_template=lambda *_args, **_kwargs: 1 / 0,
        )
        with self.assertLogs("machboost", "WARNING") as logs:
            prompt = render_chat(
                SimpleNamespace(tokenizer=broken), [{"role": "user", "content": "hi"}]
            )
        self.assertIn("ZeroDivisionError", logs.output[0])
        self.assertEqual(prompt, ("User: hi\nAssistant:", False))


if __name__ == "__main__":
    unittest.main()
