"""Stop remote requests from naming files on, or addresses behind, the server.

Local users may pass file paths and any URL. A request from a team key can only
send content inline or as a public URL, which is fetched here so the model
runtime never opens a location chosen by that request.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, fields
import http.client
import ipaddress
import os
import socket
import ssl
import time
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence
from urllib.parse import urljoin, urlsplit

from .accelerator import LiteralContext, read_context_paths, resolve_context
from .access import RequestAccess
from .team import TeamAccessError
from .vision import DEFAULT_MAX_IMAGE_BYTES, decode_data_url


ENVIRONMENT_PREFIX = "MACHBOOST_IMAGE_"
IMAGE_PART_TYPES = {"image_url", "input_image", "image"}
REDIRECT_STATUSES = {301, 302, 303, 307, 308}
READ_CHUNK_BYTES = 64 * 1024
NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")
# The other backends take repository context only through the messages.
FILE_CONTEXT_BACKENDS = {"hf", "mlx", "ollama-mlx"}
# Options that name server files. Only a trusted request may set them.
PATH_OPTIONS = ("context_paths", "context", "vision_calibration")


class ImageFetcher(Protocol):
    def fetch(self, url: str) -> bytes: ...


@dataclass(frozen=True)
class ImageFetchLimits:
    """Each field can be set with ``MACHBOOST_IMAGE_<FIELD NAME>``."""

    fetch_seconds: float = 20.0
    fetch_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    fetch_redirects: int = 3

    @classmethod
    def from_environment(cls) -> "ImageFetchLimits":
        values = {}
        for item in fields(cls):
            raw = os.environ.get(ENVIRONMENT_PREFIX + item.name.upper())
            if raw:
                values[item.name] = type(item.default)(raw)
        return cls(**values)


Resolver = Callable[..., Sequence[tuple[Any, ...]]]


class PublicImageFetcher:
    """Fetch an image without reaching loopback, private, or link-local hosts.

    The checked address is the one connected to, so a hostname cannot change its
    answer between the check and the connection.
    """

    def __init__(
        self,
        limits: Optional[ImageFetchLimits] = None,
        *,
        resolver: Resolver = socket.getaddrinfo,
    ) -> None:
        self.limits = limits or ImageFetchLimits.from_environment()
        self._resolver = resolver

    def fetch(self, url: str) -> bytes:
        deadline = time.monotonic() + self.limits.fetch_seconds
        for _ in range(self.limits.fetch_redirects + 1):
            connection, target = self._connect(url, deadline)
            try:
                host = urlsplit(url).netloc.rpartition("@")[2]
                connection.request("GET", target, headers={"Host": host, "Accept": "image/*"})
                response = connection.getresponse()
                location = response.getheader("Location")
                if response.status in REDIRECT_STATUSES and location:
                    url = urljoin(url, location)
                    continue
                if response.status != 200:
                    raise ValueError(f"image URL returned HTTP {response.status}")
                return self._read(response, deadline)
            except (OSError, http.client.HTTPException) as exc:
                raise ValueError("image URL could not be downloaded") from exc
            finally:
                connection.close()
        raise ValueError("image URL redirected too many times")

    def _connect(self, url: str, deadline: float) -> tuple[http.client.HTTPConnection, str]:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("image URL must be an http:// or https:// address")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        address = self._public_address(parsed.hostname, port)
        remaining = max(0.1, deadline - time.monotonic())
        try:
            # HTTPConnection uses an existing socket instead of resolving again.
            stream = socket.create_connection((address, port), timeout=remaining)
            if parsed.scheme == "https":
                stream = ssl.create_default_context().wrap_socket(
                    stream, server_hostname=parsed.hostname
                )
        except OSError as exc:
            raise ValueError("image URL could not be downloaded") from exc
        connection = http.client.HTTPConnection(parsed.hostname, port, timeout=remaining)
        connection.sock = stream
        target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        return connection, target

    def _public_address(self, host: str, port: int) -> str:
        try:
            rows = self._resolver(host, port, type=socket.SOCK_STREAM)
        except (OSError, UnicodeError) as exc:
            raise ValueError("image URL host could not be found") from exc
        addresses = [str(row[4][0]) for row in rows]
        if not addresses or not all(_is_public(address) for address in addresses):
            raise TeamAccessError(
                "image URLs must point to a public address", reason="image_url_denied"
            )
        return addresses[0]

    def _read(self, response: http.client.HTTPResponse, deadline: float) -> bytes:
        data = bytearray()
        while chunk := response.read1(READ_CHUNK_BYTES):
            data += chunk
            if len(data) > self.limits.fetch_bytes:
                raise ValueError(f"image exceeds {self.limits.fetch_bytes} byte limit")
            if time.monotonic() > deadline:
                raise ValueError("image URL took too long to download")
        return bytes(data)


def request_context(
    context: Any, options: dict[str, Any], access: RequestAccess, *, backend: str
) -> Any:
    """Combine literal context with any files the request may name."""
    paths = options.get("context_paths") or options.get("context")
    if not access.trusts_host_paths:
        return LiteralContext(_strings(context)) if context else None
    if not paths or backend not in FILE_CONTEXT_BACKENDS:
        return context
    limit = int(options.get("max_context_chars", 200_000))
    texts = resolve_context(context, max_chars=limit)
    texts += read_context_paths(paths, max_chars=limit - sum(map(len, texts)))
    return LiteralContext(texts)


def check_options(options: dict[str, Any], access: RequestAccess) -> None:
    if access.trusts_host_paths:
        return
    for name in PATH_OPTIONS:
        if options.get(name):
            raise TeamAccessError(
                f"{name} names files on the server, which this key cannot read",
                reason="path_denied",
            )


def request_images(
    images: Optional[Iterable[Any]], access: RequestAccess, fetcher: ImageFetcher
) -> Any:
    if access.trusts_host_paths or not images:
        return images
    return [_inline_image(image, fetcher) for image in images]


def request_messages(
    messages: Sequence[dict[str, Any]], access: RequestAccess, fetcher: ImageFetcher
) -> Sequence[dict[str, Any]]:
    if access.trusts_host_paths:
        return messages
    result = []
    for message in messages:
        row = dict(message)
        if row.get("images"):
            images = row["images"]
            row["images"] = request_images(
                (images,) if isinstance(images, (str, bytes)) else images, access, fetcher
            )
        if isinstance(row.get("content"), list):
            row["content"] = [_inline_part(part, fetcher) for part in row["content"]]
        result.append(row)
    return result


def _inline_part(part: Any, fetcher: ImageFetcher) -> Any:
    if not isinstance(part, dict) or str(part.get("type") or "") not in IMAGE_PART_TYPES:
        return part
    image = part.get("image_url", part.get("image"))
    if isinstance(image, dict):
        image = image.get("url")
    if not image:
        raise ValueError("image message part is missing its URL or payload")
    # Rebuilt from scratch so no other key can still carry the original source.
    return {"type": "image_url", "image_url": {"url": _inline_image(image, fetcher)}}


def _inline_image(source: Any, fetcher: ImageFetcher) -> str:
    value = source.decode("ascii") if isinstance(source, bytes) else str(source)
    if decode_data_url(value) is not None:
        return value
    if value.lower().startswith(("http://", "https://")):
        data = fetcher.fetch(value)
    else:
        try:
            data = base64.b64decode(value, validate=True)
        except ValueError as exc:
            raise TeamAccessError(
                "images must be sent as base64, a data URL, or a public URL",
                reason="path_denied",
            ) from exc
    return "data:application/octet-stream;base64," + base64.b64encode(data).decode("ascii")


def _is_public(address: str) -> bool:
    parsed = ipaddress.ip_address(address.partition("%")[0])
    if parsed.version == 6:
        # These forms carry an IPv4 address that a gateway may route privately.
        embedded = parsed.ipv4_mapped or parsed.sixtofour
        if embedded is None and parsed in NAT64_PREFIX:
            embedded = ipaddress.ip_address(int(parsed) & 0xFFFFFFFF)
        parsed = embedded or parsed
    return parsed.is_global and not parsed.is_multicast


def _strings(value: Any) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else tuple(str(item) for item in value)
