import unittest

from machboost.coding_text import (
    as_written,
    Edit,
    EditError,
    FilePatch,
    apply_edits,
    changed_lines,
    parse_patch,
    patched_text,
)


def patch(text, body):
    files = parse_patch(f"*** Begin Patch\n*** Update File: a.py\n{body}\n*** End Patch")
    return patched_text(text, files[0])


class EditTests(unittest.TestCase):
    def test_copied_line_numbers_are_ignored(self):
        text = "def f():\n    return 1\n"
        result, _ = apply_edits(text, [Edit("     2      return 1", "     2      return 2")])
        self.assertEqual(result, "def f():\n    return 2\n")

    def test_a_whole_file_loses_the_numbers_it_was_shown_with(self):
        self.assertEqual(as_written("     1  1. bank\n     2  \n     3    2. milk\n"), "1. bank\n\n  2. milk\n")
        self.assertEqual(as_written("     1  a"), "a")
        for real in ("", "1. bank\n2. milk\n", "1  a\n2  b\n", "     1  a\n     3  b\n", "     1  a\nb\n"):
            self.assertEqual(as_written(real), real)

    def test_wrong_indentation_is_corrected_in_the_new_text_too(self):
        text = "class A:\n    def f(self):\n        return 1\n"
        edit = Edit("def f(self):\n    return 1", "def f(self):\n    x = 1\n    return x")
        result, _ = apply_edits(text, [edit])
        self.assertEqual(result, "class A:\n    def f(self):\n        x = 1\n        return x\n")

    def test_a_loose_match_must_still_be_the_only_one(self):
        with self.assertRaisesRegex(EditError, "0 matches"):
            apply_edits("  x = 1\n    x = 1\n", [Edit("x = 1\n\n", "x = 2")])
        with self.assertRaisesRegex(EditError, "2 matches"):
            apply_edits("x\nx\n", [Edit("x", "y")])

    def test_changed_lines_are_shown_with_their_numbers(self):
        self.assertEqual(changed_lines("a\nb\nc\n", "a\nx\ny\nc\n"), "     2  x\n     3  y")
        self.assertEqual(changed_lines("a\nb\n", "a\n"), "")
        self.assertEqual(changed_lines("a\na\n", "a\na\na\n"), "     3  a")
        self.assertEqual(changed_lines("", "\n".join("abcdefghijklmnop")), "")

    def test_empty_and_pointless_edits_are_refused(self):
        for old, new in (("", "x"), ("x", "x")):
            with self.assertRaises(EditError):
                apply_edits("x", [Edit(old, new)])


class PatchTests(unittest.TestCase):
    def test_parts_apply_in_order_after_their_anchor(self):
        text = "def a():\n    pass\n\ndef b():\n    pass\n"
        self.assertEqual(
            patch(text, "@@ def b():\n-    pass\n+    return 2"),
            "def a():\n    pass\n\ndef b():\n    return 2\n",
        )
        self.assertEqual(
            patch(text, "@@\n def a():\n-    pass\n+    return 1\n@@\n def b():\n-    pass\n+    return 2"),
            "def a():\n    return 1\n\ndef b():\n    return 2\n",
        )

    def test_additions_go_after_the_anchor_or_at_the_end(self):
        self.assertEqual(patch("a\nb\n", "@@ a\n+new"), "a\nnew\nb\n")
        self.assertEqual(patch("a\nb\n", "+new"), "a\nb\nnew\n")
        self.assertEqual(patch("a\nb", "+new"), "a\nb\nnew")

    def test_unified_diffs_are_accepted(self):
        files = parse_patch(
            "diff --git a/x.py b/x.py\nindex 1..2 100644\n--- a/x.py\n+++ b/x.py\n"
            "@@ -1,2 +1,2 @@ def f():\n one\n-two\n+three\n"
            "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+hi\n--- a/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
        )
        self.assertEqual([(file.path, file.action) for file in files],
                         [("x.py", "update"), ("new.py", "add"), ("old.py", "delete")])
        self.assertEqual(patched_text("one\ntwo\n", files[0]), "one\nthree\n")

    def test_line_endings_and_indentation_of_the_file_win(self):
        self.assertEqual(patch("a\r\nb\r\n", " a\n-b\n+c"), "a\r\nc\r\n")
        self.assertEqual(patch("if x:\n        y = 1\n", "-y = 1\n+y = 2\n+z = 3"),
                         "if x:\n        y = 2\n        z = 3\n")

    def test_mistakes_say_what_is_wrong(self):
        for text, message in (
            ("just words", "a patch starts with"),
            ("", "names no files"),
        ):
            with self.assertRaisesRegex(EditError, message):
                parse_patch(text)
        with self.assertRaisesRegex(EditError, "part 1 .* a.py.*closest line is 1"):
            patch("value = 10\n", "-value = 11\n+value = 12")
        with self.assertRaisesRegex(EditError, "changes nothing"):
            patched_text("a\n", FilePatch("a.py", "update"))


if __name__ == "__main__":
    unittest.main()
