import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from machboost.coding import (
    CodingWorkspace,
    coding_system_prompt,
    coding_tools,
    project_instructions,
)


def call(name, arguments=None, call_id="call_1"):
    return {
        "id": call_id,
        "function": {"name": name, "arguments": arguments or {}},
    }


class CodingWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "app.py").write_text(
            "def greet():\n    return 'hello'\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def search_without_ripgrep(self, query):
        with patch("machboost.coding.shutil.which", return_value=None):
            return CodingWorkspace(self.root).execute(call("search_code", {"query": query}))

    def test_fallback_search_matches_and_reports_bad_patterns(self):
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules" / "skip.py").write_text("def greet()", encoding="utf-8")

        found = self.search_without_ripgrep(r"def \w+\(")
        missing = self.search_without_ripgrep("absent")
        invalid = self.search_without_ripgrep("(")

        self.assertEqual(found.content, "src/app.py:1:def greet():")
        self.assertEqual(missing.content, "No matches.")
        self.assertEqual(invalid.status, "error")
        self.assertIn("invalid regular expression", invalid.content)

    def test_fallback_search_does_not_follow_symlinks_out_of_the_workspace(self):
        with tempfile.TemporaryDirectory() as outside:
            secret = Path(outside) / "secret.txt"
            secret.write_text("needle", encoding="utf-8")
            (self.root / "file-link.txt").symlink_to(secret)
            (self.root / "folder-link").symlink_to(outside)

            self.assertEqual(self.search_without_ripgrep("needle").content, "No matches.")

    def test_fallback_search_stops_a_runaway_pattern(self):
        (self.root / "src" / "long.txt").write_text("a" * 64 + "!", encoding="utf-8")

        with patch("machboost.coding.SEARCH_TIMEOUT_SECONDS", 1):
            result = self.search_without_ripgrep("(a+)+$")

        self.assertEqual(result.status, "error")
        self.assertIn("timed out", result.content)

    def test_tool_catalog_has_bounded_file_and_shell_tools(self):
        names = [item["function"]["name"] for item in coding_tools()]

        self.assertEqual(
            names,
            [
                "list_files",
                "read_file",
                "search_code",
                "replace_in_file",
                "create_file",
                "delete_file",
                "run_command",
                "git_diff",
            ],
        )

    def test_read_list_and_search_are_allowed_in_manual_mode(self):
        workspace = CodingWorkspace(self.root)

        listed = workspace.execute(call("list_files", {"path": "."}))
        read = workspace.execute(call("read_file", {"path": "src/app.py"}))
        searched = workspace.execute(call("search_code", {"query": "greet"}))

        self.assertEqual(listed.status, "done")
        self.assertIn("src/app.py", listed.content)
        self.assertIn("return 'hello'", read.content)
        self.assertIn("src/app.py:1", searched.content)

    def test_manual_mode_prompts_before_an_edit(self):
        workspace = CodingWorkspace(self.root, permission_mode="manual")
        prompts = []
        tool_call = call(
            "replace_in_file",
            {"path": "src/app.py", "old_text": "hello", "new_text": "hi"},
        )

        denied = workspace.execute(tool_call, confirm=lambda prompt: prompts.append(prompt) or False)
        accepted = workspace.execute(tool_call, confirm=lambda _prompt: True)

        self.assertEqual(denied.status, "denied")
        self.assertEqual(prompts, ["Edit src/app.py"])
        self.assertEqual(accepted.status, "done")
        self.assertEqual(accepted.changed_path, "src/app.py")
        self.assertIn("hi", (self.root / "src" / "app.py").read_text(encoding="utf-8"))

    def test_accept_edits_allows_files_but_prompts_for_shell(self):
        workspace = CodingWorkspace(self.root, permission_mode="accept-edits")

        created = workspace.execute(
            call("create_file", {"path": "src/new.py", "content": "value = 1\n"})
        )
        command = workspace.execute(
            call("run_command", {"command": "printf ok"}),
            confirm=lambda _prompt: False,
        )

        self.assertEqual(created.status, "done")
        self.assertEqual(command.status, "denied")

    def test_plan_mode_denies_edits_and_commands(self):
        workspace = CodingWorkspace(self.root, permission_mode="plan")

        edit = workspace.execute(
            call("create_file", {"path": "nope.py", "content": ""}),
            confirm=lambda _prompt: True,
        )
        command = workspace.execute(
            call("run_command", {"command": "touch nope.py"}),
            confirm=lambda _prompt: True,
        )

        self.assertEqual(edit.status, "denied")
        self.assertEqual(command.status, "denied")
        self.assertFalse((self.root / "nope.py").exists())

    def test_bypass_runs_commands_and_delete_removes_files(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")

        command = workspace.execute(call("run_command", {"command": "printf ready"}))
        deleted = workspace.execute(call("delete_file", {"path": "src/app.py"}))

        self.assertEqual(command.status, "done")
        self.assertIn("exit_code=0\nready", command.content)
        self.assertEqual(deleted.status, "done")
        self.assertFalse((self.root / "src" / "app.py").exists())

    def test_paths_cannot_escape_workspace_or_modify_git_metadata(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")
        (self.root / ".git").mkdir()

        escaped = workspace.execute(call("read_file", {"path": "../outside.txt"}))
        metadata = workspace.execute(
            call("create_file", {"path": ".git/config", "content": "bad"})
        )

        self.assertEqual(escaped.status, "error")
        self.assertIn("outside", escaped.content)
        self.assertEqual(metadata.status, "error")
        self.assertIn(".git", metadata.content)

    def test_exact_replacement_rejects_ambiguous_matches(self):
        path = self.root / "src" / "app.py"
        path.write_text("same\nsame\n", encoding="utf-8")
        workspace = CodingWorkspace(self.root, permission_mode="bypass")

        result = workspace.execute(
            call(
                "replace_in_file",
                {"path": "src/app.py", "old_text": "same", "new_text": "new"},
            )
        )

        self.assertEqual(result.status, "error")
        self.assertIn("found 2 matches", result.content)

    def test_invalid_tool_arguments_return_an_error_result(self):
        workspace = CodingWorkspace(self.root)
        result = workspace.execute(call("read_file", "{"))

        self.assertEqual(result.status, "error")
        self.assertIn("Invalid arguments", result.content)

    def test_session_changes_exclude_untouched_files_and_keep_original(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")
        (self.root / "unrelated.txt").write_text("existing work\n")
        for old, new in (("hello", "hi"), ("hi", "welcome")):
            result = workspace.execute(call("replace_in_file", {
                "path": "src/app.py", "old_text": old, "new_text": new,
            }))
            self.assertEqual(result.status, "done")
            self.assertIn("@@", result.change_patch)
        diff = workspace.session_diff()
        self.assertIn("-    return 'hello'", diff)
        self.assertIn("+    return 'welcome'", diff)
        self.assertNotIn("unrelated", diff)

    def test_create_then_delete_has_no_net_session_changes(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")
        workspace.execute(call("create_file", {"path": "new.txt", "content": "hello\n"}))
        workspace.execute(call("delete_file", {"path": "new.txt"}))
        self.assertEqual(workspace.session_diff(), "No file-tool changes in this session.")

    def test_failed_command_is_an_error_with_output(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")
        result = workspace.execute(call("run_command", {"command": "printf failed; exit 7"}))
        self.assertEqual(result.status, "error")
        self.assertIn("exit_code=7", result.content)
        self.assertIn("failed", result.content)

    def test_timeout_preserves_partial_output(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")
        result = workspace.execute(call("run_command", {
            "command": "printf started; sleep 10", "timeout_seconds": 1,
        }))
        self.assertEqual(result.status, "error")
        self.assertIn("Timed out", result.content)
        self.assertIn("started", result.content)

    def test_command_approval_shows_the_whole_command(self):
        workspace = CodingWorkspace(self.root)
        prompts = []
        hidden = "echo ok" + " " * 200 + "; touch hidden\r\x1b[2K"
        workspace.execute(
            call("run_command", {"command": hidden}),
            confirm=lambda prompt: prompts.append(prompt) or False,
        )
        self.assertIn("; touch hidden", prompts[0])
        self.assertIn("\\r\\x1b[2K", prompts[0])
        self.assertNotIn("\x1b", prompts[0])

    def edit(self, content, **arguments):
        path = self.root / "file.txt"
        path.write_bytes(content)
        result = CodingWorkspace(self.root, permission_mode="bypass").execute(
            call("replace_in_file", {"path": "file.txt", **arguments})
        )
        return result, path.read_bytes()

    def test_edits_keep_windows_line_endings(self):
        result, content = self.edit(b"a\r\nb\r\nc\r\n", old_text="a\nb", new_text="a\nB")
        self.assertEqual(result.status, "done")
        self.assertEqual(content, b"a\r\nB\r\nc\r\n")

    def test_edits_tolerate_trailing_whitespace_only(self):
        result, content = self.edit(b"x = 1  \ny = 2\n", old_text="x = 1\ny = 2", new_text="x = 3")
        self.assertEqual((result.status, content), ("done", b"x = 3\n"))
        result, content = self.edit(b"  x = 1\n", old_text="x = 1\ny", new_text="z")
        self.assertEqual((result.status, content), ("error", b"  x = 1\n"))

    def test_replace_all_and_a_hint_for_failed_edits(self):
        result, content = self.edit(b"a a a", old_text="a", new_text="b", replace_all=True)
        self.assertEqual((result.status, content), ("done", b"b b b"))
        result, _ = self.edit(b"one\nvalue = 10\n", old_text="value = 11", new_text="")
        self.assertIn("closest line is 2: 'value = 10'", result.content)

    def test_argument_names_from_other_agents_are_accepted(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")
        result = workspace.execute(
            call("Edit", {"file_path": "src/app.py", "old_string": "hello", "new_string": "hi"})
        )
        self.assertEqual(result.status, "done")

    def test_long_output_keeps_the_end_where_failures_are(self):
        workspace = CodingWorkspace(self.root, permission_mode="bypass")
        result = workspace.execute(
            call("run_command", {"command": "seq 1 20000; echo FAILED test_x; exit 1"})
        )
        self.assertIn("exit_code=1", result.content)
        self.assertIn("characters truncated", result.content)
        self.assertTrue(result.content.endswith("FAILED test_x"))

    def test_partial_reads_say_how_to_continue(self):
        (self.root / "long.txt").write_text("line\n" * 1_000)
        (self.root / "wide.txt").write_text("x" * 500_000)
        workspace = CodingWorkspace(self.root)
        result = workspace.execute(call("read_file", {"path": "long.txt"}))
        self.assertIn("lines 1-400 of 1000; continue with start_line=401", result.content)
        result = workspace.execute(call("read_file", {"path": "wide.txt"}))
        self.assertLess(len(result.content), 3_000)

    def test_git_metadata_cannot_be_read(self):
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("token")
        result = CodingWorkspace(self.root).execute(call("read_file", {"path": ".git/config"}))
        self.assertEqual(result.status, "error")
        self.assertNotIn("token", result.content)

    def test_project_instructions_are_loaded_once_from_inside_the_workspace(self):
        self.assertEqual(project_instructions(self.root), ("", []))
        (self.root / "AGENTS.md").write_text("Use tabs.\n")
        (self.root / "CLAUDE.md").symlink_to("AGENTS.md")
        text, names = project_instructions(self.root)
        self.assertEqual(names, ["AGENTS.md"])
        self.assertIn("Use tabs.", coding_system_prompt(self.root, "manual", text))

        (self.root / "CLAUDE.md").unlink()
        with tempfile.NamedTemporaryFile("w", suffix=".md") as outside:
            outside.write("secret")
            outside.flush()
            (self.root / "CLAUDE.md").symlink_to(outside.name)
            self.assertEqual(project_instructions(self.root)[1], ["AGENTS.md"])

    def test_empty_file_can_be_read(self):
        (self.root / "empty.txt").touch()
        result = CodingWorkspace(self.root).execute(call("read_file", {"path": "empty.txt"}))
        self.assertEqual(result.status, "done")
        self.assertEqual(result.content, "File is empty.")

    def test_system_prompt_names_real_workspace_and_permission_mode(self):
        prompt = coding_system_prompt(self.root, "plan")

        self.assertIn(str(self.root), prompt)
        self.assertIn("'plan' permissions", prompt)
        self.assertIn("Never claim a file changed", prompt)


if __name__ == "__main__":
    unittest.main()
