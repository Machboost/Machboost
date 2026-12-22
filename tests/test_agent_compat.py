"""End-to-end checks for clients that expect Ollama, OpenAI, or Anthropic behaviour."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from machboost.server import MachBoostHTTPServer, RuntimeManager
from machboost.workspace import WorkspaceStore


TEXT_MODEL = "mlx-community/example"
VISION_MODEL = "mlx-community/example-vision"
CLAUDE_CODE = {"User-Agent": "claude-cli/2.0"}


@dataclass
class Stats:
    generated_tokens: int
    prompt_tokens: int = 7
    done_reason: str = "stop"


class Tokenizer:
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, **_kwargs):
        return "".join(f"<{row['role']}>{row['content']}" for row in messages)


class Service:
    def __init__(self) -> None:
        self.tokenizer = Tokenizer()
        self.model = SimpleNamespace(config={"max_position_embeddings": 1_000})

    def encode(self, text):
        return tuple(text)

    def decode(self, tokens, **_kwargs):
        return "".join(tokens)


class ScriptedAccelerator:
    """Streams a scripted answer in small pieces and records each request."""

    def __init__(self, script: dict) -> None:
        self.service = Service()
        self.script = script
        self.calls: list[dict] = []

    def generate_chat(self, messages, *, max_tokens, on_text=None, on_thinking=None, **options):
        self.calls.append({"messages": messages, "max_tokens": max_tokens, **options})
        return self._answer(on_text)

    def generate(self, prompt, *, max_tokens, on_text=None, on_thinking=None, **options):
        self.calls.append({"prompt": prompt, "max_tokens": max_tokens, **options})
        return self._answer(on_text)

    def _answer(self, on_text):
        text = self.script["text"]
        if on_text is not None:
            for offset in range(0, len(text), 5):
                on_text(text[offset : offset + 5])
        return text, Stats(len(text), done_reason=self.script.get("done_reason", "stop"))


def function_tool(name: str, **properties) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": properties}},
    }


def anthropic_tool(name: str) -> dict:
    return {"name": name, "description": f"{name} things", "input_schema": {"type": "object"}}


class CompatibilityTestCase(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.script = {"text": "hello"}
        self.accelerators: list[ScriptedAccelerator] = []
        self.server = MachBoostHTTPServer(
            ("127.0.0.1", 0),
            manager=RuntimeManager(loader=self._load),
            workspace_store=WorkspaceStore(Path(temporary.name) / "workspaces"),
        )
        thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self.addCleanup(thread.join, 2.0)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base_url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def _load(self, _config):
        accelerator = ScriptedAccelerator(self.script)
        self.accelerators.append(accelerator)
        return accelerator

    def request(self, path, payload=None, *, method=None, headers=None):
        request = Request(
            self.base_url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **(headers or {})},
            method=method,
        )
        try:
            with urlopen(request, timeout=5.0) as response:
                return response.status, response.read().decode()
        except HTTPError as error:
            with error:
                return error.code, error.read().decode()

    def json(self, path, payload=None, **options):
        status, body = self.request(path, payload, **options)
        self.assertEqual(status, 200, body)
        return json.loads(body)

    def events(self, path, payload, **options):
        status, body = self.request(path, {**payload, "stream": True}, **options)
        self.assertEqual(status, 200, body)
        return [
            json.loads(line[6:])
            for line in body.splitlines()
            if line.startswith("data: {")
        ]

    @property
    def last_call(self) -> dict:
        return self.accelerators[-1].calls[-1]

    def forwarded_tools(self) -> list[str]:
        return [tool["function"]["name"] for tool in self.last_call.get("tools") or ()]


class PromptTests(CompatibilityTestCase):
    def test_text_models_receive_plain_text_from_every_protocol(self):
        parts = [{"type": "text", "text": "What is"}, {"type": "text", "text": "2+2?"}]
        requests = {
            "/v1/messages": {"max_tokens": 9, "messages": [{"role": "user", "content": parts}]},
            "/v1/chat/completions": {"messages": [{"role": "user", "content": parts}]},
            "/v1/responses": {
                "input": [
                    {
                        "role": "user",
                        "content": [{**part, "type": "input_text"} for part in parts],
                    }
                ]
            },
        }
        for path, payload in requests.items():
            with self.subTest(path):
                self.json(path, {"model": TEXT_MODEL, **payload})
                self.assertEqual(
                    self.last_call["messages"], [{"role": "user", "content": "What is\n2+2?"}]
                )

    def test_tool_screenshots_do_not_break_a_text_only_model(self):
        image = {"type": "base64", "media_type": "image/png", "data": "AAAA"}
        self.json(
            "/v1/messages",
            {
                "model": TEXT_MODEL,
                "max_tokens": 9,
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "a", "name": "shot", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "a",
                                "content": [{"type": "image", "source": image}],
                            }
                        ],
                    },
                ],
            },
        )
        self.assertIn("cannot view images", self.last_call["messages"][-1]["content"])

    def test_attached_images_still_fail_clearly_on_a_text_only_model(self):
        status, body = self.request(
            "/v1/chat/completions",
            {
                "model": TEXT_MODEL,
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "a.png"}}],
                    }
                ],
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("vision model", body)

    def test_ollama_generate_uses_the_chat_template_unless_raw(self):
        payload = {"model": TEXT_MODEL, "prompt": "Hi", "system": "Be brief", "stream": False}
        self.assertEqual(self.json("/api/generate", payload)["response"], "hello")
        self.assertEqual(
            self.last_call["messages"],
            [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}],
        )
        self.json("/api/generate", {**payload, "raw": True})
        self.assertEqual(self.last_call["prompt"], "Hi")


class AgentTests(CompatibilityTestCase):
    def history(self, rounds, *, edits=True):
        messages = [{"role": "user", "content": "make the tests pass"}]
        for index in range(rounds):
            steps = [("Bash", {"command": "npm test"}, f"{5 - index if edits else 5} failed")]
            if edits:
                steps.append(("Edit", {"change": index}, "ok"))
            for name, arguments, result in steps:
                call_id = f"{name}_{index}"
                messages += [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": call_id, "content": result}
                        ],
                    },
                ]
        return messages

    def ask(self, messages, tools=("Bash", "Edit"), **extra):
        return self.json(
            "/v1/messages",
            {
                "model": TEXT_MODEL,
                "max_tokens": 99,
                "messages": messages,
                "tools": [anthropic_tool(name) for name in tools],
                **extra,
            },
            headers=CLAUDE_CODE,
        )

    def test_tests_can_be_rerun_after_every_edit(self):
        self.script["text"] = (
            '<tool_call>{"name":"Bash","arguments":{"command":"npm test"}}</tool_call>'
        )
        response = self.ask(self.history(4))

        self.assertEqual(self.forwarded_tools(), ["Bash", "Edit"])
        self.assertEqual(response["stop_reason"], "tool_use")
        self.assertEqual(response["content"][0]["input"], {"command": "npm test"})
        self.assertNotIn("already returned", str(self.last_call["messages"]))

    def test_a_stuck_loop_is_pointed_out_without_removing_tools(self):
        self.ask(self.history(2, edits=False))

        self.assertEqual(self.forwarded_tools(), ["Bash", "Edit"])
        self.assertIn("already returned this same result", self.last_call["messages"][-1]["content"])

    def test_a_new_request_clears_the_stuck_loop_note(self):
        messages = self.history(2, edits=False)
        messages.append({"role": "user", "content": "run them again"})
        self.ask(messages)
        self.assertNotIn("already returned", str(self.last_call["messages"]))

    def test_every_tool_and_the_whole_system_prompt_reach_the_model(self):
        names = ["Bash", "Edit", "Read", "Write", "Grep", "Glob", "TodoWrite", "Task"]
        names += ["WebFetch", "WebSearch", "NotebookEdit", "Skill", "KillShell", "Monitor"]
        system = (
            "You are an interactive agent that helps users with software engineering tasks.\n"
            "# Team rules\nNEVER touch prod.db"
        )
        self.ask([{"role": "user", "content": "fix parser.py"}], names, system=system)

        self.assertEqual(self.forwarded_tools(), names)
        self.assertEqual(self.last_call["messages"][0]["content"], system)

    def test_codex_free_form_tools_round_trip(self):
        self.script["text"] = (
            '<tool_call>{"name":"apply_patch","arguments":{"input":"*** Begin Patch"}}</tool_call>'
        )
        payload = {
            "model": TEXT_MODEL,
            "input": "patch it",
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Edit files",
                    "format": {"type": "grammar", "syntax": "lark", "definition": "start: PATCH"},
                },
                {"type": "function", "name": "shell", "parameters": {"type": "object"}},
            ],
        }
        output = self.json("/v1/responses", payload)["output"][0]
        self.assertEqual(self.forwarded_tools(), ["apply_patch", "shell"])
        self.assertIn("start: PATCH", self.last_call["tools"][0]["function"]["description"])
        self.assertEqual(output["type"], "custom_tool_call")
        self.assertEqual(output["input"], "*** Begin Patch")

        events = self.events("/v1/responses", payload)
        self.assertIn(
            "response.custom_tool_call_input.done", [event["type"] for event in events]
        )
        self.assertEqual(
            [event["sequence_number"] for event in events], list(range(len(events)))
        )

    def test_a_damaged_call_is_shown_instead_of_ending_the_turn_silently(self):
        self.script["text"] = '<tool_call>{"name": "Bash", "arguments": {"command": "ls'
        response = self.ask([{"role": "user", "content": "list files"}])
        self.assertEqual(response["content"][0]["text"], self.script["text"])

        events = self.events(
            "/v1/messages",
            {
                "model": TEXT_MODEL,
                "max_tokens": 9,
                "messages": [{"role": "user", "content": "list files"}],
                "tools": [anthropic_tool("Bash")],
            },
        )
        text = "".join(
            event["delta"].get("text", "")
            for event in events
            if event["type"] == "content_block_delta"
        )
        self.assertEqual(text, self.script["text"])


class OutputLimitTests(CompatibilityTestCase):
    messages = [{"role": "user", "content": "write"}]

    def test_output_is_uncapped_unless_the_client_sets_a_limit(self):
        chat = {"model": TEXT_MODEL, "messages": self.messages, "stream": False}
        cases = (
            ("/api/chat", chat, -1),
            ("/api/generate", {"model": TEXT_MODEL, "prompt": "x", "stream": False}, -1),
            ("/v1/chat/completions", chat, -1),
            ("/v1/chat/completions", {**chat, "max_tokens": None}, -1),
            ("/v1/chat/completions", {**chat, "max_completion_tokens": 4_000}, 4_000),
            ("/v1/chat/completions", {**chat, "max_tokens": 12}, 12),
            ("/v1/completions", {"model": TEXT_MODEL, "prompt": "x"}, -1),
        )
        for path, payload, expected in cases:
            with self.subTest(path=path, payload=payload):
                self.json(path, payload)
                self.assertEqual(self.last_call["max_tokens"], expected)

    def test_truncated_answers_are_reported_as_truncated(self):
        self.script["done_reason"] = "length"
        chat = {"model": TEXT_MODEL, "messages": self.messages}
        completion = {"model": TEXT_MODEL, "prompt": "x"}
        for path, payload in (("/v1/chat/completions", chat), ("/v1/completions", completion)):
            with self.subTest(path):
                self.assertEqual(self.json(path, payload)["choices"][0]["finish_reason"], "length")
                self.assertEqual(
                    self.events(path, payload)[-1]["choices"][0]["finish_reason"], "length"
                )
        response = self.json("/v1/responses", {"model": TEXT_MODEL, "input": "x"})
        self.assertEqual(response["status"], "incomplete")
        self.assertEqual(response["incomplete_details"], {"reason": "max_output_tokens"})
        events = self.events("/v1/responses", {"model": TEXT_MODEL, "input": "x"})
        self.assertEqual(events[-1]["type"], "response.incomplete")

    def test_an_oversized_prompt_is_an_error_each_client_understands(self):
        messages = [{"role": "user", "content": "x" * 5_000}]
        for stream in (False, True):
            with self.subTest(stream=stream):
                payload = {"model": TEXT_MODEL, "stream": stream, "messages": messages}
                status, body = self.request("/v1/messages", {**payload, "max_tokens": 32_000})
                self.assertEqual(status, 400)
                error = json.loads(body)
                self.assertEqual(error["type"], "error")
                self.assertEqual(error["error"]["type"], "invalid_request_error")
                self.assertTrue(error["error"]["message"].startswith("prompt is too long: "))

                status, body = self.request("/v1/chat/completions", payload)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(body)["error"]["code"], "context_length_exceeded")

                status, body = self.request("/api/chat", payload)
                self.assertEqual(status, 400)
                self.assertIsInstance(json.loads(body)["error"], str)

    def test_num_ctx_leaves_room_for_an_uncapped_answer(self):
        self.json(
            "/api/chat",
            {
                "model": TEXT_MODEL,
                "stream": False,
                "options": {"num_ctx": 100},
                "messages": [
                    {"role": "user", "content": "a" * 80},
                    {"role": "assistant", "content": "b" * 10},
                    {"role": "user", "content": "question"},
                ],
            },
        )
        self.assertEqual(self.last_call["messages"][-1]["content"], "question")
        self.assertGreaterEqual(self.last_call["max_tokens"], 25)

    def test_vision_models_receive_sampling_stop_and_context_options(self):
        with patch("machboost.models.native_mlx_vlm_available", return_value=True):
            self.json(
                "/api/chat",
                {
                    "model": VISION_MODEL,
                    "stream": False,
                    "messages": self.messages,
                    "options": {"stop": ["END"], "top_p": 0.5, "seed": 7, "num_ctx": 100},
                },
            )
        self.assertEqual(self.last_call["stop_strings"], ["END"])
        self.assertEqual(self.last_call["generation_options"], {"top_p": 0.5, "seed": 7})
        self.assertEqual(self.last_call["num_ctx"], 100)


class StructuredOutputTests(CompatibilityTestCase):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    def payload(self, **extra):
        return {
            "model": TEXT_MODEL,
            "messages": [{"role": "user", "content": "who?"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": self.schema}},
            **extra,
        }

    def test_json_with_a_name_is_an_answer_not_a_tool_call(self):
        self.script["text"] = '{"name":"Ada","arguments":{}}'
        choice = self.json("/v1/chat/completions", self.payload())["choices"][0]
        self.assertEqual(choice["message"]["content"], self.script["text"])
        self.assertEqual(choice["finish_reason"], "stop")
        message = self.json(
            "/api/chat",
            {**self.payload(), "response_format": None, "format": "json", "stream": False},
        )["message"]
        self.assertEqual(message, {"role": "assistant", "content": self.script["text"]})

    def test_markdown_fences_are_removed_from_json(self):
        self.script["text"] = '```json\n{"name":"Ada"}\n```'
        choice = self.json("/v1/chat/completions", self.payload())["choices"][0]
        self.assertEqual(choice["message"]["content"], '{"name":"Ada"}')
        events = self.events("/v1/chat/completions", self.payload())
        streamed = "".join(
            choice["delta"].get("content", "") for event in events for choice in event["choices"]
        )
        self.assertEqual(streamed, '{"name":"Ada"}')

    def test_a_tool_call_is_allowed_when_a_schema_is_also_set(self):
        self.script["text"] = '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
        choice = self.json(
            "/v1/chat/completions", self.payload(tools=[function_tool("lookup")])
        )["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")

    def test_answers_may_discuss_tool_markers(self):
        self.script["text"] = "Use <tool_call> to start and <|end|> to stop."
        payload = {"model": TEXT_MODEL, "messages": [{"role": "user", "content": "how?"}]}
        choice = self.json("/v1/chat/completions", payload)["choices"][0]
        self.assertEqual(choice["message"]["content"], self.script["text"])


class EndpointTests(CompatibilityTestCase):
    messages = [{"role": "user", "content": "x"}]

    def test_streams_report_the_role_and_requested_usage(self):
        payload = {
            "model": TEXT_MODEL,
            "messages": self.messages,
            "stream_options": {"include_usage": True},
        }
        events = self.events("/v1/chat/completions", payload)
        self.assertEqual(events[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(events[-1]["choices"], [])
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 5)
        payload.pop("stream_options")
        self.assertNotIn("usage", self.events("/v1/chat/completions", payload)[-1])

    def test_unsupported_fields_are_refused_instead_of_ignored(self):
        for path, base in (
            ("/v1/chat/completions", {"messages": self.messages}),
            ("/v1/completions", {"prompt": "x"}),
        ):
            for extra in ({"n": 2}, {"logprobs": True}, {"logprobs": 0}):
                with self.subTest(path=path, extra=extra):
                    status, body = self.request(path, {"model": TEXT_MODEL, **base, **extra})
                    self.assertEqual(status, 400)
                    self.assertEqual(
                        json.loads(body)["error"]["type"], "invalid_request_error"
                    )

    def test_completions_accept_one_prompt_in_a_list(self):
        self.json("/v1/completions", {"model": TEXT_MODEL, "prompt": ["only"]})
        self.assertEqual(self.last_call["prompt"], "only")
        status, _ = self.request("/v1/completions", {"model": TEXT_MODEL, "prompt": ["a", "b"]})
        self.assertEqual(status, 400)

    def test_model_lookup_probe_and_delete_verbs(self):
        self.json("/api/generate", {"model": TEXT_MODEL, "prompt": "x", "stream": False})
        self.assertEqual(self.json(f"/v1/models/{TEXT_MODEL}")["id"], TEXT_MODEL)
        status, body = self.request("/v1/models/missing")
        self.assertEqual((status, json.loads(body)["error"]["code"]), (404, "model_not_found"))
        for path in ("/", "/api/tags", "/api/version"):
            self.assertEqual(self.request(path, method="HEAD"), (200, ""))
        self.json("/api/create", {"model": "mine", "from": TEXT_MODEL})
        status, body = self.request("/api/delete", {"model": "mine"}, method="DELETE")
        self.assertEqual(status, 200, body)
        status, _ = self.request("/api/chat", {"model": TEXT_MODEL}, method="DELETE")
        self.assertEqual(status, 404)

    def test_show_describes_a_downloaded_model(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            (snapshot / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3",
                        "max_position_embeddings": 40_960,
                        "hidden_size": 2_560,
                        "quantization": {"bits": 4},
                    }
                )
            )
            (snapshot / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{% if tools %}<tool_call>{% endif %}"})
            )
            with patch("machboost.models.cached_repo_path", return_value=snapshot):
                body = self.json("/api/show", {"model": TEXT_MODEL})
        self.assertIn("completion", body["capabilities"])
        self.assertIn("tools", body["capabilities"])
        self.assertEqual(body["model_info"]["qwen3.context_length"], 40_960)
        self.assertEqual(body["details"]["quantization_level"], "4bit")
        self.assertIn("<tool_call>", body["template"])


if __name__ == "__main__":
    unittest.main()
