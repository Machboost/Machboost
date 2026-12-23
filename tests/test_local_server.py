from http.server import BaseHTTPRequestHandler
import unittest
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
