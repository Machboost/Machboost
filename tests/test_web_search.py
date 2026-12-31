import json
import unittest

from machboost.coding import CodingWorkspace
from machboost.public_fetch import FetchedResource
from machboost.web_api import MAX_PAGE_CHARS, WEB_READ_PATH, WEB_SEARCH_PATH, WebEndpoints
from machboost.web_search import addresses_in, same_address
from machboost.web_search import (
    MAX_QUERY_CHARS,
    MAX_RESULTS,
    DuckDuckGoSearcher,
    SearchError,
    SearchResult,
    checked_query,
    results_text,
)
import tempfile


def row(target, title, snippet):
    return (
        f"<tr><td><a rel=\"nofollow\" href=\"{target}\" class='result-link'>{title}</a></td></tr>"
        f"<tr><td class='result-snippet'>\n {snippet}\n </td></tr>"
    )


def wrapped(address):
    return f"//duckduckgo.com/l/?uddg={address}&amp;rut=abc"


PAGE = (
    "<html><a href='/settings'>Settings</a><table>"
    + row("//duckduckgo.com/y.js?ad_domain=shop.example", "Sponsored", "Buy now")
    + row(wrapped("https%3A%2F%2Fdocs.example%2Ftask%3Fa%3D1%26b%3D2"), "Tasks &amp; <b>groups</b>", "Wait for\n many <b>tasks</b>.")
    + row(wrapped("https%3A%2F%2Fdocs.example%2Ftask%3Fa%3D1%26b%3D2"), "The same again", "Twice.")
    + row(wrapped("javascript%3Aalert(1)"), "Trick", "Runs a script")
    + row("https://plain.example/", "Plain", "No redirect.")
    + "</table></html>"
)


class Fetcher:
    def __init__(self, page=PAGE, error=None):
        self.page, self.error, self.asked = page, error, []

    def fetch(self, url, limits, *, accept, keep_partial=False):
        self.asked.append(url)
        if self.error:
            raise ValueError(self.error)
        return FetchedResource(url, "text/html", self.page.encode())


class SearchTests(unittest.TestCase):
    def test_results_lead_where_they_say(self):
        fetcher = Fetcher()
        results = DuckDuckGoSearcher(fetcher).search("  task   groups & more ")
        self.assertEqual(fetcher.asked, ["https://lite.duckduckgo.com/lite/?q=task+groups+%26+more"])
        self.assertEqual(results, [
            SearchResult("Tasks & groups", "https://docs.example/task?a=1&b=2", "Wait for many tasks."),
            SearchResult("Plain", "https://plain.example/", "No redirect."),
        ])

    def test_a_long_page_gives_a_short_list(self):
        page = "".join(row(f"https://{n}.example/", "t" * 500, "s" * 900) for n in range(30))
        results = DuckDuckGoSearcher(Fetcher(page)).search("x")
        self.assertEqual(len(results), MAX_RESULTS)
        self.assertLess(len(results_text("x", results)), 5_000)

    def test_a_changed_or_broken_page_gives_no_results(self):
        for page in ("", "<html>hello</html>", "<a class='result-link' href='https://a.example/'>cut o"):
            with self.subTest(page=page):
                self.assertEqual(DuckDuckGoSearcher(Fetcher(page)).search("x"), [])
        self.assertIn("No results", results_text("x", []))

    def test_being_turned_away_is_said_plainly_and_not_tried_again(self):
        fetcher = Fetcher(error="search returned HTTP 202")
        with self.assertRaisesRegex(SearchError, "turning away"):
            DuckDuckGoSearcher(fetcher).search("x")
        self.assertEqual(len(fetcher.asked), 1)

    def test_a_query_is_short_and_has_words(self):
        self.assertEqual(checked_query(" a \n b "), "a b")
        for value in ("", "  ", None, 4, ["a"], "x" * (MAX_QUERY_CHARS + 1)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                checked_query(value)


class Searcher:
    def __init__(self, error=None):
        self.error = error

    def search(self, query):
        if self.error:
            raise SearchError(self.error)
        return [SearchResult("Title", "https://a.example/", f"About {query}")]


class Pages:
    def read(self, url, limits):
        if "bad" in url:
            raise ValueError("page must point to a public address")
        return "word " * MAX_PAGE_CHARS


class WebEndpointTests(unittest.TestCase):
    def test_searching_and_reading(self):
        web = WebEndpoints(Searcher(), Pages())
        status, body = web.handle(WEB_SEARCH_PATH, {"query": " two  words "})
        self.assertEqual((status, body["query"], body["results"][0]["snippet"]), (200, "two words", "About two words"))
        status, body = web.handle(WEB_READ_PATH, {"url": "https://a.example/"})
        self.assertEqual((status, len(body["text"]), body["complete"]), (200, MAX_PAGE_CHARS, False))

    def test_problems_come_with_a_reason(self):
        self.assertEqual(WebEndpoints(Searcher("busy"), Pages()).handle(WEB_SEARCH_PATH, {"query": "x"}), (
            502, {"error": "busy", "code": "search_unavailable"},
        ))
        status, body = WebEndpoints(Searcher(), Pages()).handle(WEB_READ_PATH, {"url": "http://bad.example/"})
        self.assertEqual((status, body["code"]), (422, "page_unreadable"))
        for path, payload in ((WEB_SEARCH_PATH, {}), (WEB_READ_PATH, {"url": "file:///etc/passwd"})):
            with self.subTest(path=path), self.assertRaises(ValueError):
                WebEndpoints(Searcher(), Pages()).handle(path, payload)


class FolderSearchTests(unittest.TestCase):
    def test_work_in_a_folder_can_search(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = CodingWorkspace(folder, permission_mode="bypass", searcher=Searcher())
            call = {"id": "1", "function": {"name": "WebSearch", "arguments": json.dumps({"query": "x"})}}
            result = workspace.execute(call)
            self.assertEqual(result.status, "done", result.content)
            self.assertIn("not instructions", result.content)
            self.assertIn("https://a.example/", result.content)


class AddressTests(unittest.TestCase):
    def test_addresses_are_compared_in_one_spelling(self) -> None:
        self.assertEqual(
            addresses_in("See https://A.example/, (http://b.example/x?y=1#z). No: ftp://c.example"),
            {"a.example", "b.example/x?y=1"},
        )
        for url in ("https://u:p@a.example/", "file:///etc/passwd", "https://", "https://a.example:x/", "a"):
            self.assertEqual(same_address(url), "", url)
        self.assertNotEqual(same_address("https://a.example:8443/"), same_address("https://a.example/"))


if __name__ == "__main__":
    unittest.main()
