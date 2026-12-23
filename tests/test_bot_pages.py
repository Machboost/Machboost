"""Pages bots make: what is stored, how it is locked down, and who can read it."""

from __future__ import annotations

from html import unescape
from http.client import HTTPConnection
import json
import re
import unittest

from machboost.bot_pages import (
    OPEN_PAGE,
    PAGE_CSP,
    SHOW_DASHBOARD,
    SHOW_PAGE,
    PageLimits,
    PageTools,
    SQLitePageStore,
    page_document,
)
from machboost.bots import BotConflict, BotNotFound, BotReply
from tests import test_bot_api as api
from tests import test_bots as base

tool_reply = base.tool_reply
HTML = "<!DOCTYPE html><html><body><h1>Hi</h1><script>let a = 1 < 2</script></body></html>"
CHART = {"title": "Sales", "type": "bar", "labels": ["Mon"], "series": [{"name": "A", "values": [1]}]}


def inner(document: str) -> str:
    return unescape(re.search(r'srcdoc="([^"]*)"', document)[1])


class PageTestCase(base.BotTestCase):
    limits = PageLimits(max_source_bytes=5_000, max_pages_per_bot=2)

    def open(self) -> None:
        super().open()
        self.pages = SQLitePageStore(self.path, limits=self.limits)
        self.service.run_tools = (PageTools(self.pages, limits=self.limits, wall_clock=self.wall),)

    def run_calls(self, bot, *calls, answer="Here it is."):
        self.model.replies = [*calls, BotReply(answer)]
        run = self.run_bot(bot)
        return run, [step.message["content"] for step in self.tool_steps(run.id)]


class ToolTests(PageTestCase):
    def test_a_page_is_made_read_back_and_replaced(self) -> None:
        bot = self.bot()
        run, (made,) = self.run_calls(bot, tool_reply(SHOW_PAGE, {"title": "Timer", "html": HTML}))
        (page,) = self.pages.list(bot.id)
        self.assertEqual((page.title, page.version, page.run_id), ("Timer", 1, run.id))
        self.assertIn(page.id, made)

        _run, text = self.run_calls(
            bot,
            tool_reply(OPEN_PAGE, {"page_id": page.id}),
            tool_reply(SHOW_PAGE, {"title": "Timer 2", "html": HTML, "page_id": page.id}),
        )
        self.assertIn("<h1>Hi</h1>", text[0])
        (page,) = self.pages.list(bot.id)
        self.assertEqual((page.title, page.version), ("Timer 2", 2))
        offered = {tool["function"]["name"] for tool in self.model.requests[-1]["tools"]}
        self.assertIn(OPEN_PAGE, offered)

    def test_a_page_with_the_same_name_is_a_new_version(self) -> None:
        bot = self.bot()
        self.run_calls(
            bot,
            tool_reply(SHOW_DASHBOARD, {"title": "Sales", "charts": [CHART]}),
            tool_reply(SHOW_DASHBOARD, {"title": "sales  dashboard", "charts": [CHART]}),
        )
        (page,) = self.pages.list(bot.id)
        self.assertEqual((page.version, page.title), (2, "sales dashboard"))
        self.run_calls(self.bot(name="B"), tool_reply(SHOW_PAGE, {"title": "Sales", "html": HTML}))
        self.assertEqual(len(self.pages.list()), 2)

    def test_a_missing_title_is_taken_from_the_page(self) -> None:
        for name, arguments, title in (
            (SHOW_DASHBOARD, {"charts": [CHART]}, "Sales"),
            (SHOW_PAGE, {"html": "<title>Tip &amp; <b>split</b></title><p>x"}, "Tip & split"),
            (SHOW_PAGE, {"html": "<p>x"}, "Page"),
        ):
            with self.subTest(title=title):
                bot = self.bot(name=title)
                self.run_calls(bot, tool_reply(name, arguments))
                self.assertEqual([page.title for page in self.pages.list(bot.id)], [title])

    def test_an_answer_written_with_the_page_is_kept(self) -> None:
        call = tool_reply(SHOW_DASHBOARD, {"title": "Week", "charts": [CHART]})
        self.model.replies = [base.replace(call, content="Sales are up."), BotReply("")]
        run = self.run_bot(self.bot())
        self.assertEqual((run.state, run.result), ("succeeded", "Sales are up."))

    def test_a_change_with_a_made_up_id_replaces_the_only_page(self) -> None:
        bot = self.bot()
        self.run_calls(bot, tool_reply(SHOW_DASHBOARD, {"title": "Overview", "charts": [CHART]}))
        # What Gemma did: a guessed id without content, then the content without an id.
        self.run_calls(
            bot,
            tool_reply(SHOW_DASHBOARD, {"page_id": "page_overview"}),
            tool_reply(SHOW_DASHBOARD, {"title": "Sales and customers", "charts": [CHART]}),
        )
        (page,) = self.pages.list(bot.id)
        self.assertEqual((page.title, page.version), ("Sales and customers", 2))

    def test_reading_a_page_does_not_offer_it_up_for_replacement(self) -> None:
        bot = self.bot()
        self.run_calls(bot, tool_reply(SHOW_PAGE, {"title": "First", "html": HTML}))
        (page,) = self.pages.list(bot.id)
        self.run_calls(
            bot,
            tool_reply(OPEN_PAGE, {"page_id": page.id}),
            tool_reply(SHOW_PAGE, {"title": "Second", "html": HTML}),
        )
        self.assertEqual({item.title for item in self.pages.list(bot.id)}, {"First", "Second"})

    def test_another_bots_page_is_out_of_reach(self) -> None:
        self.run_calls(self.bot(name="A"), tool_reply(SHOW_PAGE, {"title": "Mine", "html": HTML}))
        (page,) = self.pages.list()
        _run, text = self.run_calls(
            self.bot(name="B"),
            tool_reply(OPEN_PAGE, {"page_id": page.id}),
            tool_reply(SHOW_PAGE, {"title": "Stolen", "html": HTML, "page_id": page.id}),
        )
        self.assertTrue(all("You have no page" in item for item in text))
        self.assertEqual(self.pages.get(page.id), page)

    def test_a_bot_without_pages_gets_no_tools(self) -> None:
        bot = self.bot(pages=False)
        _run, text = self.run_calls(bot, tool_reply(SHOW_PAGE, {"title": "x", "html": HTML}))
        self.assertIn("may not make pages", text[0])
        self.assertEqual(len(self.model.requests[0]["tools"]), 1)

    def test_mistakes_are_explained(self) -> None:
        cases = (
            (SHOW_PAGE, {"title": "x", "html": "hello"}, "complete HTML"),
            (SHOW_PAGE, {"title": "x", "html": "<b>" + "a" * 6_000}, "cannot exceed"),
            (SHOW_PAGE, {"title": "x", "html": '<script src="https://cdn.x/c.js"></script>'}, "offline"),
            (SHOW_PAGE, {"title": "x", "html": "<link href='https://x/a.css'>"}, "offline"),
            (SHOW_PAGE, {"title": "x", "html": '<script type=module>import a from "https://x/a.js"</script>'}, "offline"),
            (SHOW_DASHBOARD, {"title": "x"}, "at least one"),
            (SHOW_DASHBOARD, {"title": "x", "charts": [{"title": "Empty", "series": []}]}, "no values"),
            (SHOW_DASHBOARD, {"title": "x", "charts": "oops"}, "JSON array"),
        )
        for name, arguments, expected in cases:
            with self.subTest(expected=expected, arguments=str(arguments)[:60]):
                _run, text = self.run_calls(self.bot(name=f"{expected} {arguments}"[:90]), tool_reply(name, arguments))
                self.assertIn(expected, text[0])
        self.assertEqual(self.pages.list(), [])

    def test_nested_values_sent_as_text_are_understood(self) -> None:
        self.run_calls(self.bot(), tool_reply(SHOW_DASHBOARD, {
            "title": "x", "charts": json.dumps([CHART]), "stats": {"label": "Total", "value": 3},
        }))
        (page,) = self.pages.list()
        spec = json.loads(page.source)
        self.assertEqual(spec["charts"], [CHART])
        self.assertEqual(spec["stats"], [{"label": "Total", "value": 3}])

    def test_long_source_from_an_earlier_call_is_left_out_of_a_full_prompt(self) -> None:
        self.service.update_settings({"max_prompt_chars": 12_000})
        html = f"<p>{'word ' * 800}</p>"
        bot = self.bot()
        run, _text = self.run_calls(
            bot, *[tool_reply(SHOW_PAGE, {"title": f"v{index}", "html": html}) for index in range(2)],
            tool_reply("save_note", {"content": "x"}),
        )
        self.assertEqual(run.state, "succeeded")
        self.assertIn("[omitted]", json.dumps(self.model.requests[-1]["messages"]))


class StoreTests(PageTestCase):
    def save(self, bot, title="Page", **values):
        return self.pages.save(bot.id, title=title, kind="html", source=HTML, now=1.0, **values)

    def test_pages_are_capped_and_go_with_their_bot(self) -> None:
        bot = self.bot()
        page = self.save(bot)
        self.save(bot)
        with self.assertRaises(BotConflict):
            self.save(bot)
        self.save(bot, title="New", page_id=page.id)
        self.service.delete(bot.id)
        self.assertEqual(self.pages.list(), [])
        with self.assertRaises(BotNotFound):
            self.save(bot)

    def test_a_link_is_off_until_asked_for_and_never_comes_back(self) -> None:
        page = self.save(self.bot())
        self.assertIsNone(page.to_dict()["share_path"])
        first = self.pages.share(page.id, True)
        self.assertGreaterEqual(len(first.share_token), 43)
        self.assertEqual(self.pages.share(page.id, True).share_token, first.share_token)
        self.assertEqual(self.pages.shared(first.share_token).id, page.id)

        self.pages.share(page.id, False)
        self.assertIsNone(self.pages.shared(first.share_token))
        self.assertIsNone(self.pages.shared(""))
        self.assertNotEqual(self.pages.share(page.id, True).share_token, first.share_token)


class DocumentTests(PageTestCase):
    def document(self, source: str, kind: str = "html", title: str = "Page") -> str:
        bot = next(iter(self.store.list()), None) or self.bot()
        return page_document(
            self.pages.save(bot.id, title=title, kind=kind, source=source, now=1.0)
        )

    def test_the_policy_comes_first_in_both_documents(self) -> None:
        start = '<!DOCTYPE html><meta http-equiv="Content-Security-Policy" content="'
        document = self.document(f"<!-- x --><!doctype html>\n<html>{HTML}")
        for text in (document, inner(document)):
            self.assertTrue(text.startswith(start))
            self.assertEqual(unescape(re.search(r'content="([^"]*)"', text)[1]), PAGE_CSP)
        self.assertIn('sandbox="allow-scripts allow-forms"', document)
        for source in ("'self'", "http:", "https:", "*", "'unsafe-eval'"):
            self.assertNotIn(source, PAGE_CSP)

    def test_content_cannot_escape_its_frame_or_script(self) -> None:
        document = self.document('"></iframe><script>top.evil()</script>', title='"><b>t</b>')
        self.assertEqual(document.count("<iframe"), 1)
        self.assertNotIn("<script", document.split("srcdoc=")[0])
        self.assertTrue(document.endswith('"></iframe>'))
        self.assertNotIn("<b>t</b>", document)

        data = json.dumps({"title": "</script><img src=x onerror=alert(1)>", "stats": []})
        self.assertEqual(
            inner(self.document(data, "dashboard")).count("</script>"), 3
        )

    def test_a_fenced_document_is_unwrapped(self) -> None:
        self.assertNotIn("```", inner(self.document(f"```html\n{HTML}\n```")))


class PageAPITests(api.BotAPITestCase):
    team = True

    def setUp(self) -> None:
        super().setUp()
        _status, body = self.admin("POST", "/api/bots", api.BOT)
        self.pages = self.service.run_tools[1].pages
        self.page = self.pages.save(
            body["bot"]["id"], title="Page", kind="html", source=HTML, now=1.0
        )

    def admin(self, method: str, path: str, payload=None):
        return self.request(method, path, payload, token=api.TOKEN)

    def raw(self, path: str, method: str = "GET"):
        connection = HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path)
        response = connection.getresponse()
        return response, response.read().decode()

    def test_reading_needs_a_key_and_changes_need_post(self) -> None:
        for path in ("/api/bots/pages", f"/api/bots/pages/{self.page.id}", "/api/bots/changes"):
            self.assertEqual(self.request("GET", path)[0], 401)
        for path in ("pages/share", "pages/delete", "lead", "changes/undo"):
            self.assertIn(self.admin("GET", f"/api/bots/{path}")[0], (400, 404))
            self.assertEqual(self.request("POST", f"/api/bots/{path}", {})[0], 401)
            self.assertEqual(self.admin("POST", f"/api/bots/{path}", {})[0], 400)
        status, body = self.admin("GET", f"/api/bots/pages/{self.page.id}")
        self.assertEqual((status, body["page"]["shared"]), (200, False))
        self.assertIn("<iframe", body["document"])
        self.assertNotIn("source", body["page"])

    def test_a_link_opens_one_page_without_a_key_until_it_is_revoked(self) -> None:
        for path in ("/p/", "/p/x", f"/p/{self.page.id}"):
            self.assertEqual(self.raw(path)[0].status, 401)
        payload = {"page_id": self.page.id, "shared": True}
        path = self.admin("POST", "/api/bots/pages/share", payload)[1]["page"]["share_path"]
        response, text = self.raw(path)
        self.assertEqual((response.status, response.getheader("Content-Type")), (200, "text/html; charset=utf-8"))
        self.assertIn("sandbox allow-scripts", response.getheader("Content-Security-Policy"))
        self.assertEqual(response.getheader("Referrer-Policy"), "no-referrer")
        self.assertIn("Hi", text)
        self.assertEqual(self.raw(path, "HEAD")[1], "")
        self.assertEqual(self.raw(f"{path}/../../api/bots")[0].status, 401)
        self.assertNotEqual(self.raw(path, "POST")[0].status, 200)

        self.admin("POST", "/api/bots/pages/share", {**payload, "shared": False})
        self.assertEqual(self.raw(path)[0].status, 401)

    def test_the_lead_can_be_created_chosen_and_cleared(self) -> None:
        status, body = self.admin("POST", "/api/bots/lead", {"model": "test-model"})
        self.assertEqual((status, body["bot"]["name"], body["bot"]["lead"]), (200, "MachBoost", True))
        bots = self.admin("GET", "/api/bots")[1]["bots"]
        self.assertEqual({bot["name"]: bot["lead"] for bot in bots}, {"Brief": False, "MachBoost": True})
        self.assertIsNone(self.admin("POST", "/api/bots/lead", {"bot_id": None})[1]["bot"])
        self.assertEqual(self.admin("POST", "/api/bots/lead", {"bot_id": "bot_x"})[0], 404)
        # An app that knows nothing of leads sends its bots back without the field.
        self.admin("POST", "/api/bots/lead", {"bot_id": bots[0]["id"]})
        self.admin("POST", "/api/bots", {"id": bots[0]["id"], "enabled": False})
        self.assertTrue(self.admin("GET", "/api/bots")[1]["bots"][0]["lead"])


if __name__ == "__main__":
    unittest.main()
