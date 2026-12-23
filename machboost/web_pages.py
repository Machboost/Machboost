"""Read public web pages as plain text on behalf of a bot."""

from __future__ import annotations

from email.message import Message
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional, Protocol
from urllib.parse import urlsplit

from .public_fetch import FetchLimits, Fetcher, PublicFetcher


HTML_TYPES = {"text/html", "application/xhtml+xml"}
TEXT_TYPES = {"application/json", "application/xml", "application/rss+xml", "application/atom+xml"}
ACCEPT = "text/html, application/xhtml+xml, text/plain, application/json;q=0.8, text/*;q=0.5"
# Long addresses are the easiest way to carry private text off this Mac.
MAX_URL_CHARS = 2_000


class PageReader(Protocol):
    def read(self, url: str, limits: FetchLimits) -> str: ...


def checked_url(value: object) -> str:
    """Return a web address, or raise ValueError with a reason fit for the model."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("url is required")
    url = value.strip()
    if len(url) > MAX_URL_CHARS:
        raise ValueError(f"url cannot exceed {MAX_URL_CHARS} characters")
    if not url.isascii() or any(ord(character) <= 32 or ord(character) == 127 for character in url):
        raise ValueError("url must be percent-encoded and contain no spaces")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("url must be an http:// or https:// address")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("url cannot contain a user name or password")
    return url


class PublicPageReader:
    def __init__(self, fetcher: Optional[Fetcher] = None) -> None:
        self.fetcher = fetcher or PublicFetcher(subject="page")

    def read(self, url: str, limits: FetchLimits) -> str:
        page = self.fetcher.fetch(checked_url(url), limits, accept=ACCEPT, keep_partial=True)
        header = Message()
        header["Content-Type"] = page.content_type or "text/html"
        kind = header.get_content_type()
        if kind not in HTML_TYPES | TEXT_TYPES and not kind.startswith("text/"):
            raise ValueError(f"page is {kind}, which cannot be read as text")
        request = {
            "url": page.url,
            "html": kind in HTML_TYPES,
            "charset": str(header.get_param("charset") or ""),
        }
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).with_name("html_text.py"))],
                input=json.dumps(request).encode("ascii") + b"\n" + page.data,
                capture_output=True,
                timeout=limits.seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("page took too long to read") from exc
        if result.returncode:
            raise ValueError("page could not be read")
        text = result.stdout.decode("utf-8", errors="replace").strip()
        note = "\n\n[the page was longer and has been cut off]" if page.truncated else ""
        return f"{page.url}\n\n{text or 'The page has no readable text.'}{note}"
