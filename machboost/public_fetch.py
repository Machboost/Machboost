"""Download from public addresses only.

Used wherever a URL comes from someone who must not reach this machine or its
network: a team key, or a bot following text it read.
"""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import ipaddress
import socket
import ssl
import threading
import time
from typing import Any, Callable, Optional, Protocol, Sequence
from urllib.parse import urljoin, urlsplit


REDIRECT_STATUSES = {301, 302, 303, 307, 308}
READ_CHUNK_BYTES = 64 * 1024
NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")

Resolver = Callable[..., Sequence[tuple[Any, ...]]]


class AddressDenied(ValueError):
    """The URL leads to an address that is not public."""


@dataclass(frozen=True)
class FetchLimits:
    seconds: float
    max_bytes: int
    redirects: int


@dataclass(frozen=True)
class FetchedResource:
    url: str
    content_type: str
    data: bytes
    truncated: bool = False


class Fetcher(Protocol):
    def fetch(
        self, url: str, limits: FetchLimits, *, accept: str, keep_partial: bool = False
    ) -> FetchedResource: ...


class PublicFetcher:
    """GET a URL without reaching loopback, private, or link-local hosts.

    The checked address is the one connected to, so a hostname cannot change its
    answer between the check and the connection. Nothing identifies the user: no
    cookies, credentials, or referrer are ever sent.
    """

    def __init__(
        self,
        *,
        subject: str = "URL",
        resolver: Resolver = socket.getaddrinfo,
        user_agent: Optional[str] = None,
    ) -> None:
        self.subject = subject
        self._resolver = resolver
        self._headers = {"User-Agent": user_agent} if user_agent else {}

    def fetch(
        self, url: str, limits: FetchLimits, *, accept: str, keep_partial: bool = False
    ) -> FetchedResource:
        deadline = time.monotonic() + limits.seconds
        for _ in range(limits.redirects + 1):
            connection, target = self._connect(url, deadline)
            # Socket timeouts restart with every byte, so a slow drip needs a hard stop.
            watchdog = threading.Timer(
                max(0.0, deadline - time.monotonic()), _hang_up, (connection.sock,)
            )
            watchdog.daemon = True
            watchdog.start()
            try:
                host = urlsplit(url).netloc.rpartition("@")[2]
                connection.request("GET", target, headers={"Host": host, "Accept": accept, **self._headers})
                response = connection.getresponse()
                location = response.getheader("Location")
                if response.status in REDIRECT_STATUSES and location:
                    url = urljoin(url, location)
                    continue
                if response.status != 200:
                    raise ValueError(f"{self.subject} returned HTTP {response.status}")
                data, truncated = self._read(response, limits, deadline, keep_partial)
                return FetchedResource(
                    url, response.getheader("Content-Type") or "", data, truncated
                )
            except (OSError, http.client.HTTPException) as exc:
                raise ValueError(f"{self.subject} could not be downloaded") from exc
            finally:
                watchdog.cancel()
                connection.close()
        raise ValueError(f"{self.subject} redirected too many times")

    def _connect(self, url: str, deadline: float) -> tuple[http.client.HTTPConnection, str]:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"{self.subject} must be an http:// or https:// address")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        address = self._public_address(parsed.hostname, port)
        remaining = max(0.1, deadline - time.monotonic())
        try:
            # HTTPConnection uses an existing socket instead of resolving again.
            stream = socket.create_connection((address, port), timeout=remaining)
            if parsed.scheme == "https":
                stream = _tls_context().wrap_socket(
                    stream, server_hostname=parsed.hostname
                )
        except OSError as exc:
            raise ValueError(f"{self.subject} could not be downloaded") from exc
        connection = http.client.HTTPConnection(parsed.hostname, port, timeout=remaining)
        connection.sock = stream
        target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        return connection, target

    def _public_address(self, host: str, port: int) -> str:
        try:
            rows = self._resolver(host, port, type=socket.SOCK_STREAM)
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"{self.subject} host could not be found") from exc
        addresses = [str(row[4][0]) for row in rows]
        if not addresses or not all(is_public(address) for address in addresses):
            raise AddressDenied(f"{self.subject} must point to a public address")
        return addresses[0]

    def _read(
        self,
        response: http.client.HTTPResponse,
        limits: FetchLimits,
        deadline: float,
        keep_partial: bool,
    ) -> tuple[bytes, bool]:
        data = bytearray()
        while chunk := response.read1(READ_CHUNK_BYTES):
            data += chunk
            if len(data) > limits.max_bytes:
                if keep_partial:
                    return bytes(data[: limits.max_bytes]), True
                raise ValueError(f"{self.subject} exceeds {limits.max_bytes} byte limit")
        if time.monotonic() >= deadline:
            raise ValueError(f"{self.subject} took too long to download")
        return bytes(data), False


def _hang_up(stream: socket.socket) -> None:
    try:
        stream.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _tls_context() -> ssl.SSLContext:
    """Trust the system's certificates plus certifi's, which are kept more current."""
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        return context
    context.load_verify_locations(certifi.where())
    return context


def is_public(address: str) -> bool:
    parsed = ipaddress.ip_address(address.partition("%")[0])
    if parsed.version == 6:
        # These forms carry an IPv4 address that a gateway may route privately.
        embedded = parsed.ipv4_mapped or parsed.sixtofour
        if embedded is None and parsed in NAT64_PREFIX:
            embedded = ipaddress.ip_address(int(parsed) & 0xFFFFFFFF)
        parsed = embedded or parsed
    return parsed.is_global and not parsed.is_multicast
