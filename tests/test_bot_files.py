"""What bots may do to files, and that nothing gets around their owner or the sandbox."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from machboost.bot_api import BotEndpoints
from machboost.bot_crew import REQUEST_ACCESS, CrewTools, SQLiteChangeLog, ensure_lead
from machboost.bot_files import FileTools, SQLiteFileChangeLog
from machboost.bots import BROWSER_BUDGET, BotBudget, BotReply
from machboost.sandbox import Access, Unconfined
from machboost.sandbox_grants import FileGrants
from machboost.sandbox_seatbelt import Seatbelt
from tests import test_bots as base
from tests.test_documents import paragraph, word

tool_reply = base.tool_reply
EDIT = ("replace_in_file", {"path": "a.py", "old_text": "1", "new_text": "2"})


class FileBotCase(base.BotTestCase):
    def open(self) -> None:
        super().open()
        self.files = FileTools(
            self.store, SQLiteFileChangeLog(self.path), stopping=self.service.stop_signal, wall_clock=self.wall
        )
        self.crew = CrewTools(self.service, SQLiteChangeLog(self.path), wall_clock=self.wall)
        self.service.run_tools = (self.crew, self.files)

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(dir="/private/tmp", prefix="machboost-test-")
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        home = mock.patch.dict(os.environ, {"MACHBOOST_HOME": str(self.base / "state")})
        home.start()
        self.addCleanup(home.stop)
        super().setUp()
        self.root = self.base / "project"
        self.root.mkdir()
        (self.root / "a.py").write_text("x = 1\n")
        (self.base / "secret").write_text("canary")

    def worker(self, files: str = "run", **values):
        return self.bot(file_root=str(self.root), files=files, **values)

    def ask(self, bot, *replies: BotReply, text: str = "please"):
        self.model.replies = list(replies)
        _message, run = self.service.send_message(bot.id, text)
        self.drain()
        return self.store.run(run.id)

    def drain(self) -> None:
        while self.service.run_next() is not None:
            pass

    def approval(self):
        (item,) = self.service.approvals()
        return item, item.to_dict()["call"]

    def decide(self, decision: str) -> None:
        item, _call = self.approval()
        self.service.decide(item.id, item.call_hash, decision)
        self.drain()

    def results(self, run) -> list[str]:
        return [step.message["content"] for step in self.tool_steps(run.id)]

    def content(self, name: str = "a.py") -> str:
        return (self.root / name).read_text()

    def offered(self) -> set[str]:
        return {tool["function"]["name"] for tool in self.model.requests[-1]["tools"]}


class AccessTests(FileBotCase):
    def test_reading_stays_the_default_and_each_level_adds_its_tools(self) -> None:
        self.assertEqual((self.bot(name="A").files, self.bot(name="B").files_ask), ("read", True))
        writes = {"replace_in_file", "write_file", "delete_file"}
        for level, expected in (("read", set()), ("edit", writes), ("run", writes | {"run_command", "git_diff"})):
            with self.subTest(level=level):
                bot = self.worker(level, name=level)
                self.ask(bot, BotReply("hi"))
                self.assertEqual(self.offered() - {"save_note", "list_files", "read_file", "search_files"}, expected)
                run = self.ask(bot, tool_reply("run_command", {"command": "touch made"}), BotReply("ok"))
                if level == "run":
                    self.decide("deny")
                else:
                    self.assertIn("may not", self.results(run)[0])
                self.assertFalse((self.root / "made").exists())

    def test_another_folder_starts_over_and_no_folder_means_no_access(self) -> None:
        bot = self.worker(files_ask=False)
        self.assertEqual(bot.budget, BROWSER_BUDGET)
        other = self.base / "other"
        other.mkdir()
        moved = self.service.configure({"id": bot.id, "file_root": str(other)})
        self.assertEqual((moved.files, moved.files_ask), ("read", True))
        kept = self.service.configure({"id": bot.id, "files": "run", "files_ask": False, "name": "New"})
        self.assertEqual((kept.files, kept.files_ask), ("run", False))
        self.service.configure({"id": bot.id, "files": "edit", "files_ask": False})
        raised = self.service.configure({"id": bot.id, "files": "run"})
        self.assertEqual((raised.files, raised.files_ask), ("run", True))
        gone = self.service.configure({"id": bot.id, "file_root": None})
        self.assertEqual((gone.files, gone.files_ask, gone.budget), ("read", True, BotBudget()))
        with self.assertRaises(ValueError):
            self.service.configure({"id": bot.id, "files": "all"})

    def test_the_main_bot_can_only_propose_it_and_always_with_questions(self) -> None:
        lead = ensure_lead(self.service, "test-model")
        self.bot(name="Fixer")
        run = self.ask(
            lead,
            tool_reply(REQUEST_ACCESS, {
                "name": "Fixer", "folder": str(self.root), "files": "run", "files_ask": False, "reason": "tests",
            }),
            BotReply("done"),
        )
        fixer = next(bot for bot in self.store.list() if bot.name == "Fixer")
        self.assertEqual((run.state, fixer.files), ("waiting_approval", "read"))
        self.assertIn("run commands", str(self.approval()[1]["arguments"]))
        self.decide("approve")
        fixer = self.store.get(fixer.id)
        self.assertEqual((fixer.file_root, fixer.files, fixer.files_ask), (str(self.root), "run", True))

    def test_work_for_another_bot_always_asks(self) -> None:
        worker = self.worker(name="Worker", files_ask=False)
        asker = self.bot(name="Asker", teammates=[worker.id])
        self.ask(
            asker, tool_reply("ask_teammate", {"name": "Worker", "message": "edit it"}),
            tool_reply("read_file", {"path": "a.py"}), tool_reply(*EDIT), BotReply("done"), BotReply("ok"),
        )
        self.assertEqual(self.content(), "x = 1\n")
        self.decide("approve")
        self.assertEqual(self.content(), "x = 2\n")


class EditTests(FileBotCase):
    def test_the_owner_sees_the_change_and_can_take_it_back(self) -> None:
        run = self.ask(self.worker("edit"), tool_reply(*EDIT), BotReply("done"))
        self.assertEqual((run.state, self.content()), ("waiting_approval", "x = 1\n"))
        call = self.approval()[1]
        self.assertIn("-x = 1\n+x = 2", call["arguments"]["change"])
        self.assertEqual(call["summary"], "Wants to edit a.py")
        self.decide("approve")
        self.assertEqual(self.content(), "x = 2\n")

        api = BotEndpoints(self.service)
        code, listed = api.get("/api/bots/file-changes", {"run_id": [run.id]})
        (change,) = listed["changes"]
        self.assertEqual((code, change["path"], change["can_undo"]), (200, "a.py", True))
        self.assertIn("+x = 2", change["patch"])
        self.assertEqual(api.get("/api/bots/file-changes/undo", {})[0], 404)
        self.assertEqual(api.post("/api/bots/file-changes/undo", {"change_id": change["id"]})[0], 200)
        self.assertEqual(self.content(), "x = 1\n")
        self.assertEqual(api.post("/api/bots/file-changes/undo", {"change_id": change["id"]})[0], 409)
        self.assertEqual(api.post("/api/bots/file-changes/undo", {"change_id": "nope"})[0], 404)

    def test_new_and_deleted_files_can_be_undone_but_newer_work_is_kept(self) -> None:
        bot = self.worker("edit", files_ask=False)
        run = self.ask(
            bot, tool_reply("write_file", {"path": "d/new.txt", "content": "n"}),
            tool_reply("delete_file", {"path": "a.py"}), BotReply("done"),
        )
        self.assertEqual(run.state, "succeeded")
        deleted, created = self.files.changes.list(bot_id=bot.id)
        self.files.undo(deleted.id)
        self.assertEqual(self.content(), "x = 1\n")
        (self.root / "d/new.txt").write_text("mine")
        with self.assertRaisesRegex(Exception, "changed since"):
            self.files.undo(created.id)
        (self.root / "d/new.txt").write_text("n")
        self.files.undo(created.id)
        self.assertFalse((self.root / "d/new.txt").exists())

    def test_a_bot_that_edits_still_reads_documents_and_sees_tables_as_they_are(self) -> None:
        (self.root / "a.docx").write_bytes(word(paragraph("Plain words")))
        (self.root / "t.csv").write_text("a,b\n1,2\n")
        run = self.ask(
            self.worker("edit"), tool_reply("read_file", {"path": "a.docx"}),
            tool_reply("read_file", {"path": "t.csv"}), BotReply("ok"),
        )
        document, table = self.results(run)
        self.assertIn("Plain words", document)
        self.assertIn("a,b", table)

    def test_undo_does_not_follow_a_link_out_of_the_folder(self) -> None:
        bot = self.worker("edit", files_ask=False)
        self.ask(bot, tool_reply("write_file", {"path": "d/s", "content": "canary"}), BotReply("done"))
        (change,) = self.files.changes.list(bot_id=bot.id)
        (self.root / "d/s").unlink()
        (self.root / "d").rmdir()
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "s").write_text("canary")
        (self.root / "d").symlink_to(outside)
        with self.assertRaises(Exception):
            self.files.undo(change.id)
        self.assertTrue((outside / "s").exists())

    def test_an_approval_does_not_cover_a_file_that_changed_meanwhile(self) -> None:
        run = self.ask(self.worker("edit"), tool_reply(*EDIT), BotReply("ok"))
        (self.root / "a.py").write_text("y = 1\n")
        self.decide("approve")
        self.assertEqual(self.content(), "y = 1\n")
        self.assertIn("does not cover", self.results(run)[0])

    def test_secrets_git_and_other_folders_stay_closed(self) -> None:
        (self.root / ".env").write_text("KEY=canary")
        (self.root / "link").symlink_to(self.root / ".env")
        (self.root / ".git").mkdir()
        bot = self.worker("edit", files_ask=False)
        calls = [
            ("read_file", {"path": ".env"}), ("read_file", {"path": "link"}),
            ("write_file", {"path": ".env", "content": "x"}), ("delete_file", {"path": ".env"}),
            ("write_file", {"path": ".env.local", "content": "x"}), ("write_file", {"path": ".git/config", "content": "x"}),
            ("write_file", {"path": "../out", "content": "x"}), ("read_file", {"path": str(self.base / "secret")}),
        ]
        run = self.ask(bot, *(tool_reply(*call) for call in calls), BotReply("ok"))
        self.assertEqual(run.state, "succeeded", run.error)
        for call, result in zip(calls, self.results(run)):
            with self.subTest(call=call):
                self.assertNotIn("canary", result)
                self.assertRegex(result, "status (denied|error)")
        self.assertEqual((self.content(".env"), sorted(os.listdir(self.base))), ("KEY=canary", ["project", "secret"]))
        self.assertEqual(self.files.changes.list(bot_id=bot.id), [])


@unittest.skipUnless(Seatbelt.available(), "only macOS has this sandbox")
class CommandTests(FileBotCase):
    def test_every_command_is_confined_and_approved_as_shown(self) -> None:
        bot = self.worker()
        run = self.ask(bot, tool_reply("run_command", {"command": f"cat a.py; cat {self.base}/secret"}), BotReply("ok"))
        call = self.approval()[1]
        self.assertEqual(call["arguments"], {"action": f"Run cat a.py; cat {self.base}/secret", "folder": str(self.root)})
        self.decide("approve")
        (result,) = self.results(run)
        self.assertIn("x = 1", result)
        self.assertNotIn("canary", result)
        self.assertIn("[Blocked by the sandbox]", result)

    def test_what_the_owner_allowed_for_their_own_work_is_not_for_bots(self) -> None:
        FileGrants().add(str(self.root), Access("read", str(self.base / "secret")))
        run = self.ask(
            self.worker(files_ask=False), tool_reply("run_command", {"command": f"cat {self.base}/secret"}), BotReply("ok")
        )
        self.assertNotIn("canary", self.results(run)[0])

    def test_the_owner_can_let_one_command_reach_one_thing_once(self) -> None:
        command = tool_reply("run_command", {"command": f"cat {self.base}/secret"})
        # Asked about what is new, even though this bot otherwise need not ask.
        run = self.ask(self.worker(files_ask=False), command, command, command, BotReply("ok"))
        self.assertEqual(run.state, "waiting_approval")
        self.assertEqual(self.approval()[1]["arguments"]["also let it, this once"], [f"read {self.base}/secret"])
        self.decide("approve")
        first, second, third = self.results(run)
        self.assertNotIn("canary", first)
        self.assertIn("canary", second)
        self.assertNotIn("canary", third)

    def test_an_empty_reply_after_a_tool_is_asked_about_once(self) -> None:
        bot = self.worker(files_ask=False)
        look = tool_reply("run_command", {"command": "echo hi"})
        run = self.ask(bot, look, BotReply(""), tool_reply(*EDIT), BotReply("done"))
        self.assertEqual((run.state, run.result, self.content()), ("succeeded", "done", "x = 2\n"))
        self.assertIn("was empty", self.model.requests[2]["messages"][-1]["content"])
        run = self.ask(bot, look, BotReply(""), BotReply(""))
        self.assertEqual((run.state, run.error), ("failed", "the model returned an empty reply"))
        run = self.ask(bot, BotReply(""))
        self.assertEqual(run.state, "failed")

    def test_nothing_is_left_running(self) -> None:
        bot = self.worker(files_ask=False)
        run = self.ask(
            bot, tool_reply("run_command", {"command": "(sleep 2; touch late) & echo up", "background": True}),
            tool_reply("run_command", {"command": "echo again"}), BotReply("ok"),
        )
        first, second = self.results(run)
        self.assertIn("up", first)
        self.assertIn("again", second)
        base.time.sleep(2.3)
        self.assertFalse((self.root / "late").exists())

    def test_without_a_sandbox_no_command_runs(self) -> None:
        with mock.patch("machboost.bot_files.project_sandbox", return_value=Unconfined()):
            run = self.ask(
                self.worker(files_ask=False), tool_reply("run_command", {"command": "touch made"}), BotReply("ok")
            )
        self.assertIn("no sandbox", self.results(run)[0])
        self.assertFalse((self.root / "made").exists())


if __name__ == "__main__":
    unittest.main()
