from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from machboost import cli
from machboost.coding_turns import MAX_NUDGES
from machboost.agent_context import AgentContext, is_context_overflow, shorten_tool_output
from machboost.client import MachBoostAPIError


def rounds(count, output="x" * 3_000):
    turns = [{"role": "user", "content": "make the tests pass"}]
    for index in range(count):
        turns.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": str(index),
                        "function": {"name": "read_file", "arguments": {"path": f"{index}.py"}},
                    }
                ],
            }
        )
        turns.append({"role": "tool", "tool_call_id": str(index), "content": output})
    return turns


class AgentContextTests(unittest.TestCase):
    def test_short_sessions_are_unchanged(self):
        turns = rounds(2)
        self.assertIs(AgentContext(100_000).fit(turns).turns, turns)

    def test_old_tool_output_is_shortened_before_anything_is_summarized(self):
        def summarize(*_args):
            raise AssertionError("no summary is needed")

        result = AgentContext(10_000, summarize=summarize).fit(rounds(8))
        lengths = [len(row["content"]) for row in result.turns if row["role"] == "tool"]
        self.assertTrue(all(length < 400 for length in lengths[:4]))
        self.assertEqual(lengths[4:], [3_000] * 4)
        self.assertIn("Shortened", result.notice)

    def test_summary_keeps_the_request_and_never_orphans_a_result(self):
        transcripts = []

        def summarize(_instruction, transcript):
            transcripts.append(transcript)
            return "Read nine files."

        context = AgentContext(4_000, summarize=summarize)
        result = context.fit(rounds(10))
        self.assertIn("Read nine files.", result.turns[0]["content"])
        self.assertIn("make the tests pass", result.turns[0]["content"])
        self.assertEqual([row["role"] for row in result.turns[1:3]], ["assistant", "tool"])
        self.assertLessEqual(context.estimate(result.turns), 3_000)
        self.assertIn("CALL read_file", transcripts[0])

    def test_a_failed_summary_falls_back_to_an_outline(self):
        def summarize(*_args):
            raise MachBoostAPIError("offline")

        text = AgentContext(4_000, summarize=summarize).fit(rounds(10)).turns[0]["content"]
        self.assertIn("- Request: make the tests pass", text)
        self.assertIn("- Ran read_file 0.py", text)

    def test_large_arguments_of_old_calls_are_shortened(self):
        turns = rounds(6)
        turns[1]["tool_calls"][0]["function"]["arguments"]["content"] = "y" * 5_000
        shortened = shorten_tool_output(turns)
        arguments = shortened[1]["tool_calls"][0]["function"]["arguments"]
        self.assertLess(len(arguments["content"]), 400)
        self.assertEqual(arguments["path"], "0.py")

    def test_limits_reported_by_the_server_are_adopted(self):
        context = AgentContext(100_000)
        error = MachBoostAPIError("prompt is too long: 9000 tokens > 8192 maximum.")
        self.assertTrue(is_context_overflow(error))
        context.shrink_after(error)
        self.assertEqual(context.window, 8_192)
        self.assertFalse(is_context_overflow(MachBoostAPIError("connection refused")))

    def test_estimates_follow_the_measured_prompt_size(self):
        context = AgentContext()
        turns = rounds(3)
        context.observe(context.estimate(turns) // 2, turns)
        self.assertAlmostEqual(
            context.estimate(turns), AgentContext().estimate(turns) // 2, delta=5
        )


class ScriptedClient:
    endpoint = "http://localhost:11435"

    def __init__(self, reply, *, window=32_768):
        self.reply = reply
        self.window = window
        self.requests = []

    def load(self, *_args, **_options):
        return {"instance": {"backend": "mlx"}}

    def show(self, _model, *, preflight, backend):
        return {"model_info": {"llama.context_length": self.window}}

    def chat(self, _model, messages, **options):
        self.requests.append((messages, options))
        reply = self.reply(len(self.requests), messages, options)
        if isinstance(reply, Exception):
            raise reply
        message = {"content": reply} if isinstance(reply, str) else {"tool_calls": [reply]}
        return iter([{"message": message, "done": True, "prompt_eval_count": 0}])


def command(text):
    return {"function": {"name": "run_command", "arguments": {"command": text}}}


class CodingAgentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_agent(self, reply, *prompts, window=32_768, arguments=()):
        client = ScriptedClient(reply, window=window)
        inputs = iter([*prompts, "/bye"])
        output, errors = io.StringIO(), io.StringIO()
        options = cli.build_parser().parse_args(
            ["code", "mlx-community/example", "--workspace", str(self.root),
             "--permission-mode", "bypass", *arguments]
        )
        with (
            patch.object(cli, "connect_resident", return_value=client),
            patch.object(cli, "ensure_resident_model"),
            patch.object(cli, "configure_chat_reasoning"),
        ):
            code = cli.run_resident_chat(
                options,
                input_func=lambda _prompt: next(inputs),
                output_stream=output,
                error_stream=errors,
            )
        self.assertEqual(code, 0)
        return client, output.getvalue(), errors.getvalue()

    def test_the_round_limit_ends_with_a_summary(self):
        def reply(number, _messages, options):
            if options["tool_choice"] == "none":
                return "Two steps done; one remains."
            return command(f"echo {number}")

        client, output, _ = self.run_agent(reply, "go", arguments=("--max-tool-rounds", "2"))
        self.assertEqual(len(client.requests), 3)
        self.assertIn("Without calling tools", client.requests[-1][0][-1]["content"])
        self.assertIn("Two steps done; one remains.", output)

    def test_the_default_limit_allows_long_tasks(self):
        def reply(number, _messages, _options):
            return "Finished." if number > 40 else command(f"echo {number}")

        client, output, _ = self.run_agent(reply, "go")
        self.assertEqual(len(client.requests), 41)
        self.assertIn("Finished.", output)

    def test_long_tasks_stay_inside_the_context_window(self):
        sizes = []

        def reply(number, messages, options):
            if "tools" not in options:
                return "Earlier output was reviewed."
            sizes.append(sum(len(str(row["content"])) for row in messages))
            return "Finished." if len(sizes) > 15 else command(f"seq 1 2000 # {number}")

        _, output, _ = self.run_agent(reply, "go", window=16_000)
        self.assertIn("Finished.", output)
        self.assertLess(max(sizes), 16_000 * 3)

    def test_an_overflow_is_compacted_and_retried(self):
        failed = []

        def reply(number, messages, options):
            if "tools" not in options:
                return "Summary."
            if number < 7:
                return command(f"echo {number}")
            if not failed:
                failed.append(number)
                return MachBoostAPIError("prompt is too long: 900 tokens > 800 maximum.")
            return "Recovered."

        client, output, errors = self.run_agent(reply, "go")
        self.assertIn("Recovered.", output)
        self.assertNotIn("generation error", errors)
        self.assertIn("Summary.", str(client.requests[-1][0]))

    def test_completed_work_is_remembered_after_a_failure(self):
        def reply(number, _messages, _options):
            if number == 1:
                return command("echo changed > file.txt")
            return MachBoostAPIError("connection lost") if number == 2 else "Yes."

        client, _, errors = self.run_agent(reply, "change the file", "did it change?")
        self.assertIn("connection lost", errors)
        history = client.requests[-1][0]
        self.assertEqual(
            [row["role"] for row in history],
            ["system", "user", "assistant", "tool", "assistant", "user"],
        )

    def test_project_instructions_reach_the_model(self):
        (self.root / "AGENTS.md").write_text("Always run make lint.")
        client, _, errors = self.run_agent(lambda *_: "Ok.", "hi")
        self.assertIn("Always run make lint.", client.requests[0][0][0]["content"])
        self.assertIn("project instructions: AGENTS.md", errors)

    def test_a_promise_without_a_tool_call_is_followed_up(self):
        def reply(number, _messages, _options):
            return {1: "I will create the file now.", 2: command("touch made")}.get(number, "Created it.")

        client, output, _ = self.run_agent(reply, "make a file")
        self.assertTrue((self.root / "made").exists())
        self.assertIn("called no tool", client.requests[1][0][-1]["content"])
        self.assertIn("Created it.", output)

    def test_promises_are_followed_up_only_a_few_times(self):
        client, _, _ = self.run_agent(lambda *_: "I will do it.", "make a file")
        self.assertEqual(len(client.requests), 1 + MAX_NUDGES)

    def test_a_reply_that_repeats_itself_is_stopped(self):
        loop = "Wait, the subtotal is 230 and not 210.\n" * 100

        def reply(number, _messages, _options):
            return loop if number == 1 else "Done."

        client, output, _ = self.run_agent(reply, "why?")
        self.assertIn("repeating itself", output)
        self.assertIn("Done.", output)
        # One message from the user in a row, as some chat templates require.
        self.assertEqual([row["role"] for row in client.requests[1][0]], ["system", "user"])

        client, output, _ = self.run_agent(lambda *_: loop, "why?")
        self.assertEqual(len(client.requests), 3)

    def test_compact_command_summarizes_on_request(self):
        def reply(_number, _messages, options):
            return "Short summary." if "tools" not in options else "Ok."

        client, output, _ = self.run_agent(reply, "one", "two", "/compact", "three")
        self.assertIn("Summarized earlier work", output)
        self.assertIn("Short summary.", str(client.requests[-1][0]))


if __name__ == "__main__":
    unittest.main()
