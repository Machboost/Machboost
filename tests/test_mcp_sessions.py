"""Connections to MCP servers: kept open, replaced when they break, and always closed."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from machboost.extensions import ExtensionStore, MCPConnectorManager
from machboost.mcp_sessions import PersistentSessions, SessionLimits

SERVER = Path(__file__).parent / "fixtures" / "mcp_difficult_server.py"


@unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP SDK is not installed")
class DifficultServerTests(unittest.TestCase):
    def setUp(self) -> None:
        # The SDK logs every stray line a server prints.
        logging.getLogger("mcp").setLevel(logging.CRITICAL)
        self.addCleanup(logging.getLogger("mcp").setLevel, logging.NOTSET)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ExtensionStore(Path(temporary.name) / "extensions.sqlite3")
        self.addCleanup(self.store.close)
        self.manager = self.connect()

    def connect(self, **limits) -> MCPConnectorManager:
        manager = MCPConnectorManager(self.store)
        manager.sessions = PersistentSessions(
            manager._connect, self.store.server, limits=SessionLimits(sweep_seconds=0.05, **limits)
        )
        self.addCleanup(manager.close)
        return manager

    def server(self, *arguments: str, **values):
        return self.store.configure_server(
            server_id=None, name="Difficult", transport="stdio", command=sys.executable,
            args=[str(SERVER), *arguments], **values,
        )

    def count(self, server, manager=None) -> str:
        return (manager or self.manager).call_tool(server.id, "count")["text"]

    def test_every_page_of_tools_is_listed(self) -> None:
        self.assertEqual(len(self.manager.list_tools(self.server().id)), 105)

    def test_state_is_kept_between_calls_and_from_several_threads(self) -> None:
        server = self.server()
        self.assertEqual([self.count(server), self.count(server)], ["1", "2"])
        found = []
        threads = [
            threading.Thread(target=lambda: found.append(self.count(server))) for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(map(int, found)), list(range(3, 11)))

    def test_a_crash_is_explained_without_secrets_and_the_next_call_works(self) -> None:
        server = self.server(env={"SECRET_KEY": "hunter2-hunter2"})
        self.count(server)
        with self.assertRaises(RuntimeError) as caught:
            self.manager.call_tool(server.id, "crash")
        self.assertIn("fatal: lost [hidden]", str(caught.exception))
        self.assertNotIn("hunter2", str(caught.exception) + str(self.store.server(server.id)
                                                               .last_error))
        self.assertEqual(self.count(server), "1")

    def test_a_server_that_cannot_start_says_why(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "missing API token"):
            self.manager.list_tools(self.server("--no-start").id)

    def test_a_stalled_call_ends_and_does_not_block_later_ones(self) -> None:
        manager = self.connect(call_seconds=1.0)
        server = self.server()
        self.count(server, manager)
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "no answer within 1 seconds"):
            manager.call_tool(server.id, "stall", {"seconds": 60})
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(self.count(server, manager), "1")

        manager.close()
        listed = subprocess.run(["pgrep", "-f", str(SERVER)], capture_output=True, text=True)
        self.assertEqual(listed.stdout, "", "a stalled server was left running")

    def test_changing_disabling_and_leaving_a_server_closes_its_connection(self) -> None:
        server = self.server()
        self.count(server)
        self.store.configure_server(
            server_id=server.id, name="Renamed", transport="stdio", command=sys.executable,
            args=[str(SERVER)], env={"OTHER": "1"},
        )
        self.assertEqual(self.count(server), "1")
        self.store.configure_server(
            server_id=server.id, name="Renamed", transport="stdio", command=sys.executable,
            args=[str(SERVER)], enabled=False,
        )
        self.eventually(lambda: not self.manager.sessions._sessions)

        manager = self.connect(idle_seconds=0.1)
        self.count(self.server(), manager)
        self.eventually(lambda: not manager.sessions._sessions)

    def eventually(self, check) -> None:
        deadline = time.monotonic() + 5
        while not check() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(check())

    def test_long_output_and_unusual_schemas_arrive_whole(self) -> None:
        server = self.server()
        text = self.manager.call_tool(server.id, "ramble", {"characters": 2_000_000})["text"]
        self.assertEqual(len(text), 2_000_000 - 1)
        book = next(tool for tool in self.manager.list_tools(server.id) if tool["name"] == "book")
        self.assertIn("$defs", book["input_schema"])


if __name__ == "__main__":
    unittest.main()
