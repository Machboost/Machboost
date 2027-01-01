"""Terminal coding agents that run on a MachBoost model."""

from __future__ import annotations

import io
import json
import os
import unittest
from unittest import mock

from machboost import cli
from machboost.agent_launch import (
    TERMINAL_AGENTS,
    TOKEN_VARIABLE,
    AgentModel,
    agent_environment,
    choose_model,
    start_agent,
)

MODEL = AgentModel("maker/coder-4bit", 40_000, sees_images=True)
ENDPOINT = "http://127.0.0.1:11435"


class EnvironmentTests(unittest.TestCase):
    def environment(self, name, **base):
        return agent_environment(TERMINAL_AGENTS[name], ENDPOINT + "/", "secret", MODEL, base)

    def test_claude_uses_the_model_for_everything_and_no_other_key(self) -> None:
        result = self.environment("claude", ANTHROPIC_API_KEY="real-key", PATH="/bin")
        self.assertNotIn("ANTHROPIC_API_KEY", result)
        self.assertEqual((result["ANTHROPIC_BASE_URL"], result["ANTHROPIC_AUTH_TOKEN"]), (ENDPOINT, "secret"))
        models = {value for name, value in result.items() if name.endswith("_MODEL")}
        self.assertEqual(models, {MODEL.name})
        self.assertEqual(result["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "40000")
        self.assertEqual(result["PATH"], "/bin")

    def test_opencode_gets_settings_that_only_name_the_key(self) -> None:
        result = self.environment("opencode")
        settings = json.loads(result["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(settings["model"], "machboost/maker/coder-4bit")
        provider = settings["provider"]["machboost"]
        self.assertEqual(provider["options"]["baseURL"], ENDPOINT + "/v1")
        self.assertEqual(provider["models"][MODEL.name]["limit"], {"context": 40_000, "output": 10_000})
        self.assertNotIn("secret", result["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(result[TOKEN_VARIABLE], "secret")

    def test_copilot_knows_what_the_model_can_read(self) -> None:
        result = self.environment("copilot")
        self.assertEqual(result["COPILOT_PROVIDER_BASE_URL"], ENDPOINT + "/v1")
        self.assertEqual(result["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"], "30000")
        self.assertEqual(result["COPILOT_PROVIDER_VISION"], "true")
        self.assertEqual(result["COPILOT_PROVIDER_API_KEY"], "secret")


class LaunchTests(unittest.TestCase):
    def launch(self, *arguments, rows=()):
        output, errors = io.StringIO(), io.StringIO()
        args = cli.build_parser().parse_args(["launch", *arguments])
        args.extra_args = ["--flag"]
        client = mock.Mock()
        client.catalog.return_value = list(rows)
        with (
            mock.patch("machboost.cli._launch_gateway", return_value=(ENDPOINT, "secret", True)),
            mock.patch("machboost.cli.MachBoostClient", return_value=client),
            mock.patch("machboost.cli.start_agent") as start,
        ):
            code = cli.run_launch(args, output_stream=output, error_stream=errors)
        return code, output.getvalue(), errors.getvalue(), start

    def test_the_first_model_that_can_use_tools_is_chosen(self) -> None:
        rows = [
            {"name": "talker", "capabilities": ["chat"]},
            {"name": "coder", "capabilities": ["chat", "tools", "vision"], "context_length": 8_192},
        ]
        code, output, _, start = self.launch("claude", rows=rows)
        self.assertEqual(code, 0)
        self.assertEqual(start.call_args.args[3:], (AgentModel("coder", 8_192, True), ["--flag"]))
        self.assertIn("coder", output)
        self.assertEqual(choose_model(rows[:1], asked=True).name, "talker")

    def test_problems_are_explained(self) -> None:
        code, _, errors, start = self.launch("opencode", rows=[{"name": "talker", "capabilities": ["chat"]}])
        self.assertEqual(code, 2)
        self.assertIn("can use tools", errors)
        self.assertIn("machboost pull", self.launch("opencode")[2])
        start.assert_not_called()
        with mock.patch("machboost.agent_launch.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Copilot CLI is not installed"):
                start_agent(TERMINAL_AGENTS["copilot"], ENDPOINT, "secret", MODEL)

    def test_the_agent_takes_over_the_terminal(self) -> None:
        execute = mock.Mock()
        with (
            mock.patch("machboost.agent_launch.shutil.which", return_value="/opt/bin/claude"),
            mock.patch.dict(os.environ, {"HOME": "/home/me"}),
        ):
            start_agent(TERMINAL_AGENTS["claude"], ENDPOINT, "secret", MODEL, ["-p", "hi"], execute=execute)
        path, command, environment = execute.call_args.args
        self.assertEqual((path, command), ("/opt/bin/claude", ["claude", "-p", "hi"]))
        self.assertEqual((environment["HOME"], environment["ANTHROPIC_MODEL"]), ("/home/me", MODEL.name))

    def test_nothing_of_the_agent_is_changed(self) -> None:
        for option in ("--restore", "--config", "--status"):
            code, output, _, start = self.launch("copilot", option)
            self.assertEqual(code, 0)
            self.assertIn("Copilot CLI", output)
            start.assert_not_called()

    def test_an_unknown_connection_is_named(self) -> None:
        errors = io.StringIO()
        store = mock.Mock()
        store.get.side_effect = KeyError("nope")
        args = cli.build_parser().parse_args(["launch", "claude", "--connection", "nope"])
        with mock.patch("machboost.cli.ConnectionStore", return_value=store):
            self.assertEqual(cli.run_launch(args, output_stream=io.StringIO(), error_stream=errors), 2)
        self.assertIn("no saved connection is named 'nope'", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
