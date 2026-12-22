"""Stop remote requests from naming files on, or addresses behind, the server.

Local users may pass file paths and any URL. A request from a team key can only
send content inline or as a public URL, which is fetched here so the model
runtime never opens a location chosen by that request.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, fields
import os
import socket
from typing import Any, Iterable, Optional, Protocol, Sequence

from .accelerator import LiteralContext, read_context_paths, resolve_context
from .access import RequestAccess
from .public_fetch import AddressDenied, FetchLimits, PublicFetcher, Resolver
from .team import TeamAccessError
from .vision import DEFAULT_MAX_IMAGE_BYTES, decode_data_url


ENVIRONMENT_PREFIX = "MACHBOOST_IMAGE_"
IMAGE_PART_TYPES = {"image_url", "input_image", "image"}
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


class PublicImageFetcher:
    """Fetch an image for a caller that must not reach this machine's network."""

    def __init__(
        self,
        limits: Optional[ImageFetchLimits] = None,
        *,
        resolver: Resolver = socket.getaddrinfo,
    ) -> None:
        self.limits = limits or ImageFetchLimits.from_environment()
        self._fetcher = PublicFetcher(subject="image URL", resolver=resolver)

    def fetch(self, url: str) -> bytes:
        limits = FetchLimits(
            seconds=self.limits.fetch_seconds,
            max_bytes=self.limits.fetch_bytes,
            redirects=self.limits.fetch_redirects,
        )
        try:
            return self._fetcher.fetch(url, limits, accept="image/*").data
        except AddressDenied as exc:
            raise TeamAccessError(str(exc), reason="image_url_denied") from exc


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


def _strings(value: Any) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else tuple(str(item) for item in value)
