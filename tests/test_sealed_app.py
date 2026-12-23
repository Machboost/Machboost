"""The app is signed, and macOS ties the permissions people gave it to that signature."""

from pathlib import Path
import re
import unittest

SOURCES = Path(__file__).parents[1] / "machboost"
# A command that starts with the app's own Python, up to the end of its first arguments.
STARTS_PYTHON = re.compile(r"[\[(]\s*(?:os\.path\.realpath\()?sys\.executable\)?,(?P<arguments>[^\])]*)")


class SealedAppTests(unittest.TestCase):
    def test_helper_processes_leave_no_bytecode_in_the_app(self):
        found = {
            f"{path.name}:{path.read_text()[:match.start()].count(chr(10)) + 1}": match["arguments"]
            for path in sorted(SOURCES.rglob("*.py"))
            for match in STARTS_PYTHON.finditer(path.read_text())
        }

        self.assertGreaterEqual(len(found), 4)
        self.assertEqual([place for place, arguments in found.items() if '"-B"' not in arguments], [])


if __name__ == "__main__":
    unittest.main()
