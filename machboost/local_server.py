"""The web server that everything in MachBoost listens with."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
from socketserver import TCPServer


class LocalHTTPServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        """Bind without Python's lookup of this Mac's name.

        Nothing here uses the name, and some networks take half a minute to answer.
        """
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
