"""Search the web for a bot or a chat.

The words of a search go to a search service on the internet, and nothing else does: no
cookies, account, or address of this Mac beyond what any web request shows.
"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import re
from typing import Any, Optional, Protocol, Sequence
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

from . import __version__
from .public_fetch import FetchLimits, Fetcher, PublicFetcher


WEB_SEARCH = "web_search"
# Long searches find nothing, and are a way to carry private text off this Mac.
MAX_QUERY_CHARS = 300
MAX_RESULTS = 8
MAX_TITLE_CHARS = 160
MAX_SNIPPET_CHARS = 300
SEARCH_LIMITS = FetchLimits(seconds=15.0, max_bytes=512 * 1024, redirects=2)


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "snippet": self.snippet}


class SearchError(ValueError):
    """The search service gave no results, with a reason fit for the model."""


class WebSearcher(Protocol):
    def search(self, query: str) -> list[SearchResult]: ...


def checked_query(value: object) -> str:
    """Return the words to search for, or raise ValueError with a reason fit for the model."""
    query = " ".join(value.split()) if isinstance(value, str) else ""
    if not query:
        raise ValueError("query is required")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query cannot exceed {MAX_QUERY_CHARS} characters")
    return query


def search_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": WEB_SEARCH,
            "description": "Search the web. Returns titles, addresses, and short excerpts. "
            "Open a result with read_web_page before relying on its details.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def addresses_in(text: str) -> set[str]:
    """Every web address in a text, in a form that can be compared."""
    found = (same_address(word) for word in re.findall(r"https?://[^\s<>\"'`]+", text))
    return {address for address in found if address}


def same_address(url: str) -> str:
    """One spelling for an address, or nothing for one that is not plain."""
    try:
        parts = urlsplit(url.strip().rstrip(".,;:!?)]}*"))
        host, port = parts.hostname, parts.port
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https") or not host or "@" in parts.netloc:
        return ""
    place = host if port in (None, 80, 443) else f"{host}:{port}"
    path = "" if parts.path == "/" else parts.path
    return f"{place}{path}{'?' + parts.query if parts.query else ''}"


def results_text(query: str, results: Sequence[SearchResult]) -> str:
    if not results:
        return f"No results for {query!r}. Try other words."
    lines = [f"Results for {query!r}:"]
    for number, result in enumerate(results, 1):
        lines.append(f"{number}. {result.title}\n   {result.url}\n   {result.snippet}".rstrip())
    return "\n".join(lines)


class DuckDuckGoSearcher:
    """DuckDuckGo's page for simple browsers. It needs no account."""

    ADDRESS = "https://lite.duckduckgo.com/lite/"

    def __init__(self, fetcher: Optional[Fetcher] = None) -> None:
        # It says who is asking, so that the service can turn it away if it wants to.
        self.fetcher = fetcher or PublicFetcher(
            subject="search", user_agent=f"MachBoost/{__version__}"
        )

    def search(self, query: str) -> list[SearchResult]:
        url = f"{self.ADDRESS}?{urlencode({'q': checked_query(query)})}"
        try:
            page = self.fetcher.fetch(url, SEARCH_LIMITS, accept="text/html", keep_partial=True)
        except ValueError as exc:
            # It answers 202 when it wants to see a person. That is its decision to make.
            if "HTTP 202" in str(exc) or "HTTP 429" in str(exc):
                raise SearchError(
                    "The search service is turning away automatic searches for now. "
                    "Try again later, or open a known address with read_web_page."
                ) from exc
            raise SearchError(f"The search did not work: {exc}") from exc
        reader = _ResultPage(page.url)
        reader.feed(page.data.decode("utf-8", errors="replace"))
        reader.close()
        return reader.results[:MAX_RESULTS]


class _ResultPage(HTMLParser):
    """Collects the links and excerpts that the page marks as results."""

    def __init__(self, url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._url = url
        self._target: Optional[str] = None
        self._text: Optional[list[str]] = None
        self._closes = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        values = dict(attrs)
        kinds = (values.get("class") or "").split()
        if tag == "a" and "result-link" in kinds:
            self._target = _destination(urljoin(self._url, values.get("href") or ""))
            self._text, self._closes = [], "a"
        elif tag == "td" and "result-snippet" in kinds:
            self._text, self._closes = [], "td"

    def handle_data(self, data: str) -> None:
        if self._text is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._text is None or tag != self._closes:
            return
        text, self._text = " ".join("".join(self._text).split()), None
        if tag == "a":
            if self._target and text and all(self._target != item.url for item in self.results):
                self.results.append(SearchResult(text[:MAX_TITLE_CHARS], self._target, ""))
            else:
                self._target = None
        elif self._target and self.results:
            found = self.results[-1]
            self.results[-1] = SearchResult(found.title, found.url, text[:MAX_SNIPPET_CHARS])
            self._target = None


def _destination(link: str) -> Optional[str]:
    """Where a result leads. Results are wrapped in a redirect; advertisements stay on the service."""
    parsed = urlsplit(link)
    if parsed.hostname and parsed.hostname.endswith("duckduckgo.com"):
        link = (parse_qs(parsed.query).get("uddg") or [""])[0]
        parsed = urlsplit(link)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return None if parsed.hostname.endswith("duckduckgo.com") else link
