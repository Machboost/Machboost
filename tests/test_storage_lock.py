"""Servers that open the same new database at the same moment."""

from __future__ import annotations

import multiprocessing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from machboost.storage import write_ahead

OPENERS = 4
ROUNDS = 25


def _open(path: str, start, results) -> None:
    start.wait()
    connection = sqlite3.connect(path, timeout=30.0)
    try:
        write_ahead(connection)
        results.put("ok")
    except sqlite3.Error as exc:
        results.put(str(exc))
    finally:
        connection.close()


class WriteAheadTests(unittest.TestCase):
    def test_servers_can_open_a_new_database_together(self) -> None:
        context = multiprocessing.get_context("fork")
        for _ in range(ROUNDS):
            with tempfile.TemporaryDirectory() as folder:
                path, start, results = str(Path(folder, "new.sqlite3")), context.Event(), context.Queue()
                openers = [context.Process(target=_open, args=(path, start, results)) for _ in range(OPENERS)]
                for opener in openers:
                    opener.start()
                start.set()
                self.assertEqual([results.get(timeout=30) for _ in openers], ["ok"] * OPENERS)
                for opener in openers:
                    opener.join()

    def test_a_database_that_stays_locked_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "held.sqlite3")
            holder, late = sqlite3.connect(path), sqlite3.connect(path, timeout=0.0)
            self.addCleanup(holder.close)
            self.addCleanup(late.close)
            holder.execute("BEGIN EXCLUSIVE")
            with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                write_ahead(late, wait=0.05)


if __name__ == "__main__":
    unittest.main()
