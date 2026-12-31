"""HTTP surface that lets the app's chats search the web and read public pages."""

from __future__ import annotations

from typing import Any, Optional

from .public_fetch import FetchLimits
from .web_pages import PageReader, PublicPageReader, checked_url
from .web_search import DuckDuckGoSearcher, SearchError, WebSearcher, checked_query


WEB_SEARCH_PATH = "/api/web/search"
WEB_READ_PATH = "/api/web/read"
WEB_PATHS = frozenset({WEB_SEARCH_PATH, WEB_READ_PATH})
PAGE_LIMITS = FetchLimits(seconds=20.0, max_bytes=1_000_000, redirects=3)
# A long page would push the conversation out of a small model's memory.
MAX_PAGE_CHARS = 24_000


class WebEndpoints:
    """Go online for the owner of this Mac. Only POST, so that no link can trigger it."""

    def __init__(
        self, searcher: Optional[WebSearcher] = None, pages: Optional[PageReader] = None
    ) -> None:
        self.searcher = searcher or DuckDuckGoSearcher()
        self.pages = pages or PublicPageReader()

    def handle(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self._search(payload) if path == WEB_SEARCH_PATH else self._read(payload)

    def _search(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        query = checked_query(payload.get("query"))
        try:
            results = self.searcher.search(query)
        except SearchError as exc:
            return 502, {"error": str(exc), "code": "search_unavailable"}
        return 200, {
            "schema": "machboost.web-search.v1",
            "query": query,
            "results": [result.to_dict() for result in results],
        }

    def _read(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        url = checked_url(payload.get("url"))
        try:
            text = self.pages.read(url, PAGE_LIMITS)
        except ValueError as exc:
            return 422, {"error": str(exc), "code": "page_unreadable"}
        return 200, {
            "schema": "machboost.web-page.v1",
            "url": url,
            "text": text[:MAX_PAGE_CHARS],
            "complete": len(text) <= MAX_PAGE_CHARS,
        }
