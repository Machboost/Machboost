from http.server import BaseHTTPRequestHandler
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from machboost import __version__
from machboost.client import ensure_server
from machboost.local_server import LocalHTTPServer
from machboost.relay import LoopbackRelayServer
from machboost.server import MachBoostHTTPServer


class LocalServerTests(unittest.TestCase):
    def test_starting_never_waits_for_a_name(self):
        with patch("socket.getfqdn", side_effect=AssertionError("looked up a name")):
            with LocalHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server:
                self.assertEqual((server.server_name, server.server_port), server.server_address)

    def test_every_server_uses_it(self):
        for kind in (MachBoostHTTPServer, LoopbackRelayServer):
            with self.subTest(kind=kind.__name__):
                self.assertTrue(issubclass(kind, LocalHTTPServer))

    def test_a_project_cannot_pass_itself_off_as_machboost(self):
        with tempfile.TemporaryDirectory() as folder:
            home, project, flag = Path(folder, "home"), Path(folder, "project"), Path(folder, "ran")
            package = project / "machboost"
            home.mkdir()
            package.mkdir(parents=True)
            for name in ("__init__", "__main__"):
                (package / f"{name}.py").write_text(f"open({str(flag)!r}, 'w').close()\n")
            with socket.create_server(("127.0.0.1", 0)) as free:
                port = free.getsockname()[1]
            settings = {
                "HOME": str(home), "MACHBOOST_HOME": str(home / "state"),
                "MACHBOOST_WORKSPACE_HOME": str(home / "workspaces"), "MACHBOOST_NO_APP_AUTOSTART": "1",
            }
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(project)
            with patch.dict(os.environ, settings):
                client, _ = ensure_server(f"http://127.0.0.1:{port}", timeout=10)
                try:
                    self.assertEqual(client.health()["version"], __version__)
                finally:
                    client.shutdown()
            os.chdir("/")
            self.assertFalse(flag.exists())


if __name__ == "__main__":
    unittest.main()
