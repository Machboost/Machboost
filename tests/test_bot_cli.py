from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from machboost import cli
from machboost.bot_cli import (
    describe_schedule,
    interval_seconds,
    local_timezone,
    printable,
    run_bot,
    weekday_numbers,
)
from machboost.bot_files import FileTools
from machboost.bots import BotReply
from machboost.client import MachBoostClient
from machboost.coding import FileChange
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

    def test_file_access_edits_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            self.add("--folder", folder, "--files", "edit")
            (bot,) = self.service.store.list()
            self.assertEqual((bot.files, bot.files_ask), ("edit", True))
            self.ok("set", "Brief", "--files-without-asking")
            self.assertFalse(self.service.store.get(bot.id).files_ask)
            self.assertIn("(edit)", self.ok("show", "Brief"))
            self.ok("set", "Brief", "--files", "run")
            self.assertIn("(run, asks)", self.ok("show", "Brief"))
            self.assertIn("changed no files", self.ok("edits", "Brief"))

            (root / "a").write_text("new\n")
            log = next(tools for tools in self.service.run_tools if isinstance(tools, FileTools)).changes
            run = self.service.run_now(bot.id)
            change = log.record(self.service.store.get(bot.id), run, FileChange("a", b"old\n", b"new\n"), now=1e10)
            self.assertIn("-old\n+new\n", self.ok("edits", "Brief"))
            self.assertIn("undone: a", self.ok("undo", change.id))
            self.assertEqual((root / "a").read_text(), "old\n")

    def test_the_main_bot_is_created_chosen_and_cleared(self) -> None:
        code, _output, errors = self.run_cli("lead")
        self.assertEqual(code, 2)
        self.assertIn("bot lead --model", errors)
        self.assertIn("MachBoost is your main bot", self.ok("lead", "--model", "test-model"))
        self.assertIn("MachBoost (bot_", self.ok("lead"))
        self.add()
        self.ok("lead", "Brief")
        self.assertIn("Brief", self.ok("lead"))
        self.ok("lead", "--clear")
        self.assertIsNone(self.service.store.lead())

    def test_changes_can_be_listed_and_undone(self) -> None:
        self.add()
        crew = self.service.run_tools[0]
        (bot,) = self.service.store.list()
        change = crew.changes.record("run_1", bot, "created", {}, now=1.0)
        self.assertIn(change.id, self.ok("changes"))
        self.assertIn("undone: created Brief", self.ok("undo", change.id))
        self.assertIn("(undone)", self.ok("changes"))
        self.assertEqual(self.service.store.list(), [])

    def test_pages_can_be_exported_shared_and_deleted(self) -> None:
        self.add()
        (bot,) = self.service.store.list()
        pages = self.service.run_tools[1].pages
        page = pages.save(bot.id, title="Week\x1b[2J", kind="html", source="<b>hi</b>", now=1.0)
        self.assertNotIn("\x1b", self.ok("pages", "Brief"))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "week.html"
            self.ok("page", page.id, "--export", str(target))
            self.assertIn("<iframe", target.read_text())
            self.assertEqual(self.run_cli("page", page.id, "--export", str(target))[0], 2)
        self.assertIn("/p/", self.ok("page", page.id, "--share"))
        self.assertIn("/p/", self.ok("pages"))
        self.assertIn("no longer works", self.ok("page", page.id, "--no-share"))
        self.ok("page", page.id, "--delete")
        self.assertIn("no pages yet", self.ok("pages"))

    def test_memory_can_be_searched_changed_and_forgotten(self) -> None:
        self.ok("add", "Brief", "--model", "m", "--instructions", "x")
        self.assertIn("nothing remembered yet", self.ok("memory", "Brief"))
        added = self.ok("memory", "Brief", "--add", "My sister is Ana").split()[-1]
        self.ok("memory", "Brief", "--add", "I like tea")
        found = self.ok("memory", "Brief", "--search", "SISTER")
        self.assertIn("you added\n  My sister is Ana", found)
        self.assertNotIn("tea", found)

        self.ok("memory", "Brief", "--edit", added, "My sister is Eva")
        self.ok("memory", "Brief", "--share", added)
        self.assertIn("(shared with every bot)\n  My sister is Eva", self.ok("memory", "Brief"))
        self.ok("memory", "Brief", "--unshare", added)
        self.assertNotIn("shared", self.ok("memory", "Brief"))
        self.ok("memory", "Brief", "--delete", added)
        self.ok("set", "Brief", "--no-memory")
        self.assertIn("memory is off", self.ok("memory", "Brief"))
        self.assertIn("forgot 1 memories", self.ok("memory", "Brief", "--forget-everything"))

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

    def talk(self, *lines: object) -> str:
        """Chat with typed lines while the service works between polls."""
        with (
            patch("builtins.input", side_effect=[*lines, EOFError]),
            patch("machboost.bot_cli.time.sleep", side_effect=lambda _s: self.service.run_next()),
        ):
            return self.ok("chat", "Brief")

    def test_chat(self) -> None:
        self.add()
        output = self.talk("hello", "", "/clear")
        self.assertIn("Brief> All clear.", output)
        self.assertIn("conversation cleared", output)
        (bot,) = self.service.store.list()
        self.assertEqual(self.service.messages(bot.id), [])

        self.service.model.complete = lambda *_args, **_values: BotReply("")
        self.assertIn("[the model returned an empty reply]", self.talk("hello", "/exit"))

    def test_chat_asks_about_approvals_on_the_way(self) -> None:
        self.add("--web", "ask")
        self.service.tools.pages = Mock()
        self.service.tools.pages.read.return_value = "page"
        call = {"function": {"name": "read_web_page", "arguments": {"url": "https://a.example/"}}}
        replies = [BotReply("", (call,)), BotReply("Read it.")]
        self.service.model.complete = lambda *_args, **_values: replies.pop(0)

        output = self.talk("read it", "y")

        self.assertIn("https://a.example/", output)
        self.assertIn("Brief> Read it.", output)
        self.service.tools.pages.read.assert_called_once()

    def test_interrupting_a_chat_stops_the_run(self) -> None:
        self.add()
        with (
            patch("builtins.input", side_effect=["hello", EOFError]),
            patch("machboost.bot_cli.time.sleep", side_effect=KeyboardInterrupt),
        ):
            self.assertIn("[stopped]", self.ok("chat", "Brief"))
        self.assertEqual(self.service.runs()[0].state, "cancelled")

    def test_access_flags(self) -> None:
        self.add("--no-notify")
        with tempfile.TemporaryDirectory() as folder:
            self.ok(
                "add", "Files", "--model", "m", "--instructions", "x", "--folder", folder,
                "--teammate", "brief",
            )
        bots = {bot.name: bot for bot in self.service.store.list()}
        self.assertEqual((bots["Brief"].notify, bots["Brief"].web), (False, "off"))
        self.assertEqual(bots["Files"].teammates, (bots["Brief"].id,))
        self.assertIn("teammates: Brief", self.ok("show", "Files"))

        output = self.ok("set", "Files", "--web", "allow", "--no-teammates")
        self.assertIn("warning:", output)
        changed = self.service.store.get(bots["Files"].id)
        self.assertEqual((changed.web, changed.teammates), ("allow", ()))
        self.assertEqual(self.run_cli("set", "Files")[0], 2)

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
