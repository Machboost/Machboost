"""Turn an HTML page into readable text. Nothing on the page is executed.

Runs as its own process, because a page built to exhaust the parser can only be
stopped by stopping the process.
"""

from __future__ import annotations

import codecs
from html.parser import HTMLParser
import json
import re
import sys
from typing import Optional
from urllib.parse import urljoin, urlsplit


HIDDEN_TAGS = {
    "script", "style", "noscript", "template", "svg", "math", "iframe", "object",
    "canvas", "select", "textarea",
}
VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "source", "track", "wbr",
}
# Their end tags may be left out, so a hidden one cannot be matched reliably.
OPTIONAL_END_TAGS = {
    "p", "li", "dt", "dd", "td", "th", "tr", "tbody", "thead", "tfoot", "option",
    "optgroup", "colgroup", "body", "html", "head",
}
BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
    "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6",
    "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table", "td",
    "th", "title", "tr", "ul",
}
HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)
META_CHARSET = re.compile(rb"<meta[^>]{0,256}?charset\s*=\s*[\"']?([A-Za-z0-9_.:-]{1,40})", re.I)
META_SCAN_BYTES = 4096
MAX_LINKS = 40
MAX_LINK_TEXT = 80


class _ReadableText(HTMLParser):
    def __init__(self, url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.url = url
        self.parts: list[str] = []
        self.links: dict[str, str] = {}
        self._skipping: Optional[str] = None
        self._depth = 0
        self._link: Optional[str] = None
        self._link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if self._skipping is not None:
            self._depth += tag == self._skipping
            return
        values = dict(attrs)
        # Text a reader cannot see is a common place to hide instructions.
        hidden = tag in HIDDEN_TAGS or (
            tag not in OPTIONAL_END_TAGS
            and ("hidden" in values or HIDDEN_STYLE.search(values.get("style") or ""))
        )
        if hidden and tag not in VOID_TAGS:
            self._skipping, self._depth = tag, 1
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")
        if tag == "a" and values.get("href"):
            self._link, self._link_text = values["href"], []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag in VOID_TAGS:
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if self._skipping is not None:
            self._depth -= tag == self._skipping
            if self._depth == 0:
                self._skipping = None
            return
        if tag == "a":
            self._finish_link()
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skipping is None:
            self.parts.append(data)
            if self._link is not None:
                self._link_text.append(data)

    def _finish_link(self) -> None:
        if self._link is None:
            return
        text = " ".join("".join(self._link_text).split())[:MAX_LINK_TEXT]
        try:
            address = urljoin(self.url, self._link.strip()).partition("#")[0]
            readable = urlsplit(address).scheme in {"http", "https"}
        except ValueError:
            readable = False
        if readable and text and address != self.url and len(self.links) < MAX_LINKS:
            self.links.setdefault(address, text)
        self._link = None


def page_text(html: str, url: str) -> str:
    parser = _ReadableText(url)
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    text = "\n".join(line for line in lines if line)
    if parser.links:
        text += "\n\nLinks:\n" + "\n".join(
            f"- {label}: {address}" for address, label in parser.links.items()
        )
    return text


def decode(data: bytes, charset: str = "") -> str:
    """Prefer a byte-order mark, then the HTTP header, then the page's own tag."""
    for mark, name in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if data.startswith(mark):
            return data.decode(name, errors="replace")
    declared = META_CHARSET.search(data[:META_SCAN_BYTES])
    for name in (charset, declared.group(1).decode("ascii") if declared else ""):
        if name:
            try:
                return data.decode(name, errors="replace")
            except (LookupError, ValueError):
                continue
    return data.decode("utf-8", errors="replace")


def main() -> int:
    header = json.loads(sys.stdin.buffer.readline())
    text = decode(sys.stdin.buffer.read(), header["charset"])
    if header["html"]:
        text = page_text(text, header["url"])
    sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
