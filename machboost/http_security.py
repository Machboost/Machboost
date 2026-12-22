"""Decide which browser and proxy requests may use a server without a token.

A web page can send requests to a loopback server, and DNS rebinding can make
its own hostname resolve to loopback. Browsers always send Host, and send Origin
on cross-site writes, so both are checked before a request is trusted for being
local. Requests that carry a valid token do not need this check.
"""

from __future__ import annotations

from email.message import Message
import ipaddress
import os
from typing import Iterable, Optional, Protocol
from urllib.parse import urlsplit


ALLOWED_ORIGINS_ENV = "MACHBOOST_ALLOWED_ORIGINS"
# Docker Desktop forwards this name to the host's loopback interface.
DEFAULT_ALLOWED_HOSTS = ("localhost", "host.docker.internal")
# Browser extensions and desktop web views; a website cannot use these schemes.
DEFAULT_ALLOWED_SCHEMES = (
    "app",
    "chrome-extension",
    "moz-extension",
    "safari-web-extension",
    "tauri",
    "vscode-webview",
)
WEB_SCHEMES = {"http", "https"}


class RequestGuard(Protocol):
    def denial(self, headers: Message) -> Optional[str]:
        """Return why an unauthenticated request is refused, or None to allow it."""


class AllowlistRequestGuard:
    """Allow loopback, known local clients, and explicitly configured origins.

    A configured entry is a hostname (``chat.example.com``), which is accepted as
    both Host and Origin, a web origin (``https://chat.example.com``), which is
    accepted only as an Origin, or a scheme (``myapp://``).
    """

    def __init__(self, allowed: Iterable[str] = ()) -> None:
        self._hosts = set(DEFAULT_ALLOWED_HOSTS)
        self._schemes = set(DEFAULT_ALLOWED_SCHEMES)
        self._origins: set[tuple[str, str, Optional[int]]] = set()
        for entry in allowed:
            self._allow(entry)

    @classmethod
    def from_environment(cls, extra: Iterable[str] = ()) -> "AllowlistRequestGuard":
        configured = os.environ.get(ALLOWED_ORIGINS_ENV, "").split(",")
        return cls(entry for entry in (*configured, *extra) if entry.strip())

    def denial(self, headers: Message) -> Optional[str]:
        hosts = headers.get_all("Host", [])
        origins = headers.get_all("Origin", [])
        # HTTP/1.0 tools may omit Host. Browsers cannot.
        if len(hosts) > 1 or (hosts and not self._host_allowed(_hostname("//" + hosts[0]))):
            return "this Host is not allowed"
        if len(origins) > 1 or (origins and not self._origin_allowed(origins[0])):
            return "this Origin is not allowed"
        return None

    def _allow(self, entry: str) -> None:
        value = entry.strip().lower()
        if "*" in value:
            raise ValueError("allowed origins must be listed individually, without wildcards")
        scheme, separator, rest = value.partition("://")
        if not separator:
            host = _hostname("//" + value)
            if host is None or "/" in value:
                raise ValueError(f"invalid allowed origin: {entry}")
            self._hosts.add(host)
        elif scheme in WEB_SCHEMES:
            origin = _web_origin(value)
            if origin is None:
                raise ValueError(f"invalid allowed origin: {entry}")
            self._origins.add(origin)
        elif scheme and not rest:
            self._schemes.add(scheme)
        else:
            raise ValueError(f"invalid allowed origin: {entry}")

    def _host_allowed(self, host: Optional[str]) -> bool:
        # DNS rebinding needs a hostname, so any literal address is safe here.
        return host is not None and (self._local_name(host) or _address(host) is not None)

    def _local_name(self, host: str) -> bool:
        address = _address(host)
        return (
            host in self._hosts
            or host.endswith(".localhost")
            or (address is not None and address.is_loopback)
        )

    def _origin_allowed(self, value: str) -> bool:
        scheme = value.partition("://")[0].lower()
        if scheme in self._schemes:
            return True
        origin = _web_origin(value)
        return origin is not None and (
            origin in self._origins or self._local_name(origin[1])
        )


def _hostname(value: str) -> Optional[str]:
    try:
        host = urlsplit(value).hostname
    except ValueError:
        return None
    return host.rstrip(".") or None if host else None


def _web_origin(value: str) -> Optional[tuple[str, str, Optional[int]]]:
    try:
        parsed = urlsplit(value.strip().lower())
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in WEB_SCHEMES or not parsed.hostname or parsed.path.strip("/"):
        return None
    default_port = 443 if parsed.scheme == "https" else 80
    return parsed.scheme, parsed.hostname.rstrip("."), port or default_port


def _address(host: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None
