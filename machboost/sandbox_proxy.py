"""The only way out to the internet for a sandboxed command.

macOS blocks every connection except to this Mac itself, so commands are pointed at this
proxy, which opens encrypted connections to the allowed sites and to nothing else. It
looks up names itself, because a name lookup alone can already carry data out.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import select
import socket
import threading
from typing import BinaryIO, Callable, Optional, Protocol

from .local_server import LocalHTTPServer
from .public_fetch import AddressDenied, Fetcher, FetchLimits, PublicFetcher, is_public

HTTPS_PORT = 443
CONNECT_SECONDS = 20
IDLE_SECONDS = 300
CHUNK_BYTES = 64 * 1024
MAX_CONNECTIONS = 64
# Go checks certificates through a macOS service that itself downloads whatever address a
# certificate names. That service stays closed, and MachBoost fetches Go's packages for it.
GO_PATH = "/go/"
GO_SITE = "proxy.golang.org"
# Its checksums come from a second site, which a package proxy may pass on.
GO_SUMS = "sumdb/sum.golang.org/"
GO_SUMS_SITE = "sum.golang.org"
GO_LIMITS = FetchLimits(seconds=120, max_bytes=256 * 1024 * 1024, redirects=3)

MAX_HELLO_BYTES = 16 * 1024 + 5
HANDSHAKE_RECORD, CLIENT_HELLO = 22, 1
SERVER_NAME, ENCRYPTED_HELLO = 0, 0xFE0D


class SiteGate(Protocol):
    """Decides on sites, and hears about those that were refused."""

    def permits(self, site: str) -> bool: ...

    def refused(self, site: str) -> None: ...


class SiteProxy:
    def __init__(
        self,
        gate: SiteGate,
        *,
        fetcher: Optional[Fetcher] = None,
        connect: Optional[Callable[[str], socket.socket]] = None,
    ) -> None:
        self.gate = gate
        self.fetcher = fetcher or PublicFetcher(subject="The package")
        self.connect = connect or connect_publicly
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        proxy = self

        class Handler(_Handler):
            owner = proxy

        self._server = LocalHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, name="machboost-site-proxy", daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class _Handler(BaseHTTPRequestHandler):
    owner: SiteProxy
    timeout = CONNECT_SECONDS
    # Nothing may be read ahead, since what follows the request belongs to the site.
    rbufsize = 0

    def log_message(self, format: str, *args: object) -> None:
        # Addresses can hold private data, and nobody reads this log.
        return None

    def do_CONNECT(self) -> None:
        site, _, port = self.path.rpartition(":")
        site = site.strip("[]").lower().rstrip(".")
        if port != str(HTTPS_PORT) or not self.owner.gate.permits(site):
            self._refuse(site or self.path)
            return
        if not self.owner.slots.acquire(blocking=False):
            self.send_error(503, "Too many connections")
            return
        try:
            self._tunnel(site)
        finally:
            self.owner.slots.release()

    def _tunnel(self, site: str) -> None:
        self.close_connection = True
        try:
            remote = self.owner.connect(site)
        except (OSError, ValueError):
            self.send_error(502, "The site could not be reached")
            return
        with remote:
            self.send_response(200, "Connection established")
            self.end_headers()
            self.wfile.flush()
            # Many sites share one address. The name inside the encrypted connection
            # decides which of them answers, so it has to be the allowed one.
            hello = read_hello(self.rfile)
            name = hello_site(hello) if hello else None
            if name != site:
                if name:
                    self.owner.gate.refused(name)
                return
            try:
                remote.sendall(hello)
                _relay(self.connection, remote)
            except OSError:
                return

    def do_GET(self) -> None:
        if not self.path.startswith(GO_PATH):
            self._refuse(self.path.partition("://")[2].partition("/")[0] or self.path)
            return
        if not self.owner.gate.permits(GO_SITE):
            self._refuse(GO_SITE)
            return
        path = self.path[len(GO_PATH):]
        if path == f"{GO_SUMS}supported":
            self._answer(b"")
            return
        site, path = (GO_SUMS_SITE, path[len(GO_SUMS):]) if path.startswith(GO_SUMS) else (GO_SITE, path)
        try:
            found = self.owner.fetcher.fetch(f"https://{site}/{path}", GO_LIMITS, accept="*/*")
        except (OSError, ValueError) as exc:
            # Go asks for things that do not exist as a matter of course. A connection that
            # failed is something else, and must not look like a package that is missing.
            failed = isinstance(exc, OSError) or isinstance(exc.__cause__, OSError)
            self.send_error(*((502, "The package could not be downloaded") if failed else (404,)))
            return
        self._answer(found.data, found.content_type)

    def _answer(self, data: bytes, kind: str = "") -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = lambda self: self._refuse(
        self.path.partition("://")[2].partition("/")[0] or self.path
    )

    def _refuse(self, site: str) -> None:
        self.close_connection = True
        site = "".join(character for character in site[:200] if character.isprintable())
        self.owner.gate.refused(site)
        self.send_error(403, "Blocked by the MachBoost sandbox")


def connect_publicly(site: str) -> socket.socket:
    """Connect to the address that was checked, so a name cannot lead into this network."""
    rows = socket.getaddrinfo(site, HTTPS_PORT, type=socket.SOCK_STREAM)
    addresses = [str(row[4][0]) for row in rows]
    if not addresses or not all(is_public(address) for address in addresses):
        raise AddressDenied("the site must have a public address")
    error: OSError = OSError("no address")
    for address in addresses:
        try:
            return socket.create_connection((address, HTTPS_PORT), timeout=CONNECT_SECONDS)
        except OSError as exc:
            error = exc
    raise error


def _relay(local: socket.socket, remote: socket.socket) -> None:
    local.settimeout(IDLE_SECONDS)
    remote.settimeout(IDLE_SECONDS)
    ends = {local: remote, remote: local}
    while ends:
        ready, _, _ = select.select(list(ends), [], [], IDLE_SECONDS)
        if not ready:
            return
        for source in ready:
            data = source.recv(CHUNK_BYTES)
            if data:
                ends[source].sendall(data)
                continue
            try:
                ends[source].shutdown(socket.SHUT_WR)
            except OSError:
                return
            del ends[source]


def read_hello(stream: BinaryIO) -> Optional[bytes]:
    """Read the first encrypted-connection record, and not a byte more."""
    try:
        header = _exactly(stream, 5)
        length = int.from_bytes(header[3:5], "big")
        if header[0] != HANDSHAKE_RECORD or length + 5 > MAX_HELLO_BYTES:
            return None
        return header + _exactly(stream, length)
    except (EOFError, OSError):
        return None


def _exactly(stream: BinaryIO, count: int) -> bytes:
    data = b""
    while len(data) < count:
        part = stream.read(count - len(data))
        if not part:
            raise EOFError("the connection ended early")
        data += part
    return data


def hello_site(record: bytes) -> Optional[str]:
    """The site a TLS greeting asks for, or None when it does not say so openly."""
    try:
        reader = _Bytes(record[5:])
        if reader.number(1) != CLIENT_HELLO:
            return None
        hello = _Bytes(reader.vector(3))
        hello.take(2 + 32)
        hello.vector(1)
        hello.vector(2)
        hello.vector(1)
        extensions = _Bytes(hello.vector(2))
        site = None
        while extensions.left:
            kind, data = extensions.number(2), extensions.vector(2)
            if kind == ENCRYPTED_HELLO:
                return None
            if kind == SERVER_NAME:
                names = _Bytes(_Bytes(data).vector(2))
                if site is not None or names.number(1) != 0:
                    return None
                site = names.vector(2).decode("ascii").lower().rstrip(".")
                if names.left:
                    return None
        return site
    except (IndexError, UnicodeDecodeError):
        return None


class _Bytes:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._at = 0

    @property
    def left(self) -> int:
        return len(self._data) - self._at

    def take(self, count: int) -> bytes:
        if count > self.left:
            raise IndexError("the message ends too early")
        self._at += count
        return self._data[self._at - count : self._at]

    def number(self, size: int) -> int:
        return int.from_bytes(self.take(size), "big")

    def vector(self, size: int) -> bytes:
        return self.take(self.number(size))

