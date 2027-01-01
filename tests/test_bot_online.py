"""Bots that think with an online model."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from machboost.bot_online import BotModels, OnlineBotModel, online_model
from machboost.bots import BotCancelled, BotConfig, BotReply
from machboost.providers import ProviderStore

TOOL = {"type": "function", "function": {"name": "list_files", "parameters": {"type": "object"}}}


class OnlineBotTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.sent: list[dict] = []
        self.packets: list[dict] = []
        self.store = ProviderStore(
            Path(folder.name) / "team.sqlite3",
            stream_transport=lambda _config, _path, payload, _headers, _cancel: self._answer(payload),
        )
        self.addCleanup(self.store.close)
        self.provider = self.store.configure(
            name="Router", base_url="https://models.example/v1", models=("maker/large:free",), api_key="secret",
        )
        self.model = OnlineBotModel(self.store)

    def _answer(self, payload):
        self.sent.append(payload)
        return list(self.packets)

    def bot(self, model=None, **values) -> BotConfig:
        name = model or f"online:{self.provider.id}:maker/large:free"
        return BotConfig("Mach", "Help.", name, id="bot", **values)

    def complete(self, bot, messages=({"role": "user", "content": "hi"},), tools=(TOOL,), **options):
        shown: list[str] = []
        options = {"max_tokens": 50, "cancel_event": threading.Event(), "on_text": shown.append, **options}
        return self.model.complete(bot, messages, tools, **options), shown

    def test_an_answer_streams_and_keeps_its_tool_calls(self) -> None:
        call = {"index": 0, "id": "c1", "function": {"name": "list_files", "arguments": "{}"}}
        self.packets = [
            {"choices": [{"delta": {"content": "Let me "}}]},
            {"choices": [{"delta": {"content": "look.", "tool_calls": [call]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 9, "completion_tokens": 7}},
        ]
        reply, shown = self.complete(self.bot(thinking="high"))
        self.assertEqual(shown, ["Let me ", "look."])
        self.assertEqual((reply.content, reply.tokens, reply.truncated), ("Let me look.", 7, False))
        self.assertEqual(reply.tool_calls[0]["function"]["name"], "list_files")
        self.assertEqual(self.sent[0]["model"], "maker/large:free")
        self.assertEqual((self.sent[0]["reasoning_effort"], self.sent[0]["tool_choice"]), ("high", "auto"))

    def test_earlier_tool_calls_are_sent_as_providers_expect_them(self) -> None:
        self.packets = [{"choices": [{"delta": {"content": "ok"}, "finish_reason": "length"}]}]
        reply, _ = self.complete(
            self.bot(),
            [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {"a": 1}}}]},
                {"role": "tool", "content": "x", "tool_call_id": "c1", "name": "f"},
            ],
            tools=(),
        )
        self.assertTrue(reply.truncated)
        first, second = self.sent[0]["messages"]
        self.assertEqual(first["tool_calls"], [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}])
        self.assertEqual(second, {"role": "tool", "content": "x", "tool_call_id": "c1"})
        self.assertNotIn("tools", self.sent[0])

    def test_stopping_a_bot_stops_its_request(self) -> None:
        stopped = threading.Event()
        stopped.set()
        with self.assertRaises(BotCancelled):
            self.complete(self.bot(), cancel_event=stopped)
        self.assertEqual(self.sent, [])

    def test_only_an_online_name_leaves_this_mac(self) -> None:
        local, online = mock.Mock(), mock.Mock()
        local.complete.return_value = online.complete.return_value = BotReply("x")
        models = BotModels(local, online)
        models.complete(self.bot("qwen3:4b"), [], ())
        online.complete.assert_not_called()
        models.complete(self.bot(), [], ())
        local.complete.assert_called_once()
        online.complete.assert_called_once()
        self.assertIsNone(online_model("mlx-community/online:model"))
        for wrong in ("online:", "online:p", "online::m"):
            with self.assertRaises(ValueError):
                online_model(wrong)


if __name__ == "__main__":
    unittest.main()
