from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from machboost.storage import private_file
from machboost.team import TeamStore
from machboost.workspace import WorkspaceStore


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


class PrivateStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        previous = os.umask(0o022)
        self.addCleanup(os.umask, previous)

    def test_team_database_and_its_log_are_private_from_the_first_run(self) -> None:
        store = TeamStore(self.root / "state" / "team.sqlite3")
        self.addCleanup(store.close)
        store.create_key("one")
        self.assertEqual(mode(self.root / "state"), 0o700)
        files = list((self.root / "state").iterdir())
        self.assertIn("team.sqlite3-wal", {item.name for item in files})
        self.assertEqual({mode(item) for item in files}, {0o600})

    def test_workspace_index_is_private(self) -> None:
        source = self.root / "source"
        source.mkdir()
        (source / "a.py").write_text("x = 1\n", encoding="utf-8")
        store = WorkspaceStore(self.root / "workspaces")
        store.index(store.register(source).id)
        files = [item for item in store.home.rglob("*") if item.is_file()]
        self.assertGreaterEqual(len(files), 2)
        self.assertEqual({mode(item) for item in files}, {0o600})

    def test_existing_databases_are_tightened_and_keep_their_data(self) -> None:
        path = self.root / "old.sqlite3"
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE t (v)")
        connection.close()
        path.chmod(0o644)
        private_file(path)
        self.assertEqual(mode(path), 0o600)
        connection = sqlite3.connect(path)
        self.assertEqual(connection.execute("SELECT count(*) FROM t").fetchone(), (0,))
        connection.close()


if __name__ == "__main__":
    unittest.main()
