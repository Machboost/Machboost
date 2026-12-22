from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from machboost import cli
from machboost.bot_cli import (
    describe_schedule,
    interval_seconds,
    local_timezone,
    printable,
    run_bot,
    weekday_numbers,
)
from machboost.bots import BotReply
from machboost.client import MachBoostClient
from tests.test_bot_api import BotAPITestCase


class BotCLITests(BotAPITestCase):
    def run_cli(self, *arguments: str) -> tuple[int, str, str]:
        endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"
        args = cli.build_parser().parse_args(["bot", *arguments, "--endpoint", endpoint])
        output, errors = io.StringIO(), io.StringIO()
        with patch(
            "machboost.bot_cli.ensure_server",
            return_value=(MachBoostClient(endpoint, timeout=10), False),
        ):
            code = run_bot(args, output_stream=output, error_stream=errors)
        return code, output.getvalue(), errors.getvalue()

    def ok(self, *arguments: str) -> str:
        code, output, errors = self.run_cli(*arguments)
        self.assertEqual((code, errors), (0, ""), output)
        return output

    def add(self, *arguments: str) -> str:
        return self.ok(
            "add", "Brief", "--model", "test-model", "--instructions", "Summarise.", *arguments
        )

    def waiting(self) -> dict:
        self.add()
        (bot,) = self.service.store.list()
        run = self.service.run_now(bot.id)
        self.service.store.claim_next(0)
        self.service.store.request_approval(
            run.id,
            "call",
            {"tool": "close_issue", "server_id": "mcp_1", "arguments": {"id": "\x1b[2J7"}},
            now=0,
            expires_at=4e9,
        )
        return json.loads(self.ok("approvals", "--json"))[0]

    def test_add_list_show_and_remove(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.add("--daily", "08:30", "--days", "mon,fri", "--timezone", "UTC", "--folder", folder)
            (bot,) = self.service.store.list()
            self.assertEqual(bot.file_root, str(Path(folder).resolve()))
        self.assertEqual((bot.schedule.weekdays, bot.grants), ((0, 4), ()))

        listed = self.ok("list")
        self.assertIn("mon,fri 08:30 UTC", listed)
        self.assertIn("this computer is awake", listed)
        self.assertIn("Summarise.", self.ok("show", "brief"))
        self.assertEqual(json.loads(self.ok("show", bot.id, "--json"))["bot"]["id"], bot.id)
        self.ok("remove", "Brief")
        self.assertIn("no bots yet", self.ok("list"))

    def test_run_history_and_logs(self) -> None:
        self.add()
        run_id = self.ok("run", "Brief").split()[-1]
        self.service.model.complete = lambda *_args, **_values: BotReply("Bad \x1b[31mtext")
        self.service.run_next()

        logs = self.ok("logs", run_id)

        self.assertIn("succeeded", logs)
        self.assertNotIn("\x1b", logs)
        self.assertIn(run_id, self.ok("runs", "Brief"))
        self.assertIn("already finished", self.ok("stop", run_id))

    def test_run_can_wait_for_the_result(self) -> None:
        self.add()
        with patch(
            "machboost.bot_cli.time.sleep", side_effect=lambda _seconds: self.service.run_next()
        ):
            self.assertIn("All clear.", self.ok("run", "Brief", "--wait"))

    def test_approval_is_shown_before_it_is_confirmed(self) -> None:
        approval = self.waiting()
        with patch("builtins.input", return_value=""):
            code, output, _ = self.run_cli("approve", approval["id"])
        self.assertEqual(code, 1)
        self.assertIn("close_issue", output)
        self.assertNotIn("\x1b", output)
        self.assertEqual(len(self.service.approvals()), 1)

        with patch("builtins.input", return_value="y"):
            self.assertIn("approved", self.ok("approve", approval["id"]))
        self.assertEqual(self.service.approvals(), [])
        self.assertEqual(self.run_cli("approve", approval["id"], "--yes")[0], 2)

    def test_deny(self) -> None:
        self.assertIn("denied", self.ok("deny", self.waiting()["id"]))

    def test_connector_tools_are_pinned_when_granted(self) -> None:
        listed = {
            "tools": [
                {
                    "server_id": "mcp_1",
                    "server_name": "Tracker",
                    "tool": name,
                    "description": "Issues\nmore",
                    "fingerprint": f"{name}-print",
                }
                for name in ("find", "close")
            ],
            "errors": {"mcp_2": "Mail: offline"},
        }
        with patch.object(self.service, "available_tools", return_value=listed):
            self.assertIn("Tracker/find  Issues\n", self.ok("tools"))
            self.add("--allow-read", "tracker/find", "--ask", "mcp_1/close")
            code, _, errors = self.run_cli(
                "add", "x", "--model", "m", "--instructions", "x", "--ask", "Mail/send"
            )
        self.assertEqual(code, 2)
        self.assertIn("offline", errors)
        (bot,) = self.service.store.list()
        self.assertEqual(
            {(grant.tool, grant.effect, grant.mode, grant.fingerprint) for grant in bot.grants},
            {("find", "read", "allow", "find-print"), ("close", "write", "ask", "close-print")},
        )

    def test_pause_enable_and_settings(self) -> None:
        self.add("--every", "2h")
        self.ok("pause")
        self.assertIn("paused", self.ok("list"))
        self.ok("resume")
        self.ok("disable", "Brief")
        self.assertIn("disabled", self.ok("list"))
        self.ok("enable", "Brief")
        output = self.ok("settings", "inference_policy=shared", "max_active_runs=2")
        self.assertIn("inference_policy=shared", output)
        self.assertEqual(self.service.store.settings().max_active_runs, 2)

    def test_errors_are_short(self) -> None:
        for arguments in (
            ("show", "missing"),
            ("logs", "run_missing"),
            ("settings", "nope"),
            ("add", "x", "--model", "m", "--instructions", "x", "--days", "mon"),
            ("add", "x", "--model", "m", "--instructions", "x", "--daily", "8am"),
        ):
            with self.subTest(arguments=arguments):
                code, _, errors = self.run_cli(*arguments)
                self.assertEqual(code, 2)
                self.assertTrue(errors.startswith("machboost bot error: "))


class BotCLIHelperTests(unittest.TestCase):
    def test_dispatch(self) -> None:
        with patch("machboost.cli.run_bot", return_value=0) as run:
            self.assertEqual(cli.main(["bot", "list"]), 0)
        run.assert_called_once()

    def test_parsing(self) -> None:
        self.assertEqual(interval_seconds("90m"), 5400)
        self.assertEqual(weekday_numbers("sunday, Mon"), [0, 6])
        for parse, value in ((interval_seconds, "0m"), (interval_seconds, "5"), (weekday_numbers, "x")):
            with self.subTest(value=value), self.assertRaises(Exception):
                parse(value)

    def test_formatting(self) -> None:
        self.assertEqual(describe_schedule({"kind": "interval", "every_seconds": 5400}), "every 90m")
        self.assertEqual(describe_schedule({"kind": "manual"}), "manual")
        self.assertEqual(printable("a\n\x07\u202eb"), "a\n\ufffd\ufffdb")

    def test_local_timezone_comes_from_the_system_link(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ"):
            cli.os.environ.pop("TZ", None)
            zone = Path(directory).resolve() / "zoneinfo" / "Europe" / "Madrid"
            zone.parent.mkdir(parents=True)
            zone.touch()
            link = Path(directory) / "localtime"
            link.symlink_to(zone)
            self.assertEqual(local_timezone(link), "Europe/Madrid")
            self.assertEqual(local_timezone(zone.parent.parent), "UTC")


if __name__ == "__main__":
    unittest.main()
