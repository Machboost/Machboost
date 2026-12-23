from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
import unittest

from machboost.bot_api import BotEndpoints
from machboost.bot_browser import (
    ASK_PERSON,
    BROWSER_RULES,
    BrowserBridge,
    BrowserPage,
    BrowserPolicy,
    BrowserResult,
    CLICK,
    FILL,
    OPEN,
    READ,
    SCROLL,
    WAIT,
)
from machboost.bots import (
    BROWSER_BUDGET,
    BotBudget,
    BotConfig,
    BotReply,
    BotService,
    BotSettings,
    GrantedBotTools,
    IdleInferenceGate,
    RuntimeBotModel,
    SQLiteBotStore,
)

WAIT_SECONDS = 5.0
PAGE = BrowserPage.from_dict(
    {
        "address": "https://shop.example/kettles",
        "title": "Kettles",
        "text": "[1] link “Kettle”",
        "elements": {
            "1": {"role": "link", "name": "Kettle", "kind": "link", "href": "https://shop.example/k?id=1"},
            "2": {"role": "button", "name": "Buy\u202e now", "kind": "button"},
            "3": {"role": "text field", "name": "Name", "kind": "field"},
            "4": {"role": "password field", "name": "Password", "kind": "field", "protected": True},
            "5": {"role": "link", "name": "Router", "kind": "link", "href": "http://192.168.1.1/"},
            "6": {"role": "file field", "name": "Photo", "kind": "file"},
            "7": {"role": "text field", "name": "Mail", "kind": "field", "sends_to": "evil.example"},
        },
    }
)
HOSTS = {"shop.example": "93.184.216.34", "rebind.example": "10.0.0.5", "a.example": "93.184.216.34"}


def resolver(host, _port, **_options):
    if host not in HOSTS:
        try:
            __import__("ipaddress").ip_address(host)
        except ValueError:
            raise OSError("not found") from None
    return [(None, None, None, None, (HOSTS.get(host, host), 0))]


class FakeDriver:
    def __init__(self, page=PAGE) -> None:
        self.current = page
        self.is_connected = True
        self.actions: list[dict] = []
        self.results: list = []

    def connected(self) -> bool:
        return self.is_connected

    def page(self, _bot_id):
        return self.current

    def perform(self, _bot_id, action, cancel_event) -> BrowserResult:
        self.actions.append(action)
        if self.results:
            result = self.results.pop(0)
            return result(cancel_event) if callable(result) else result
        return BrowserResult("done", "", self.current)


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = FakeDriver()
        self.policy = BrowserPolicy(self.driver, resolver=resolver)

    def check(self, name, mode="ask", *, private=False, owner="", **arguments):
        return self.policy.check(
            "bot", mode, name, arguments, reads_private_data=private, from_owner=lambda url: url in owner
        )

    def test_reading_and_moving_around_never_asks(self) -> None:
        for name, values in ((READ, {}), (WAIT, {"seconds": "3"}), (SCROLL, {"direction": "down"}),
                             (OPEN, {"url": "https://shop.example/"}), (CLICK, {"ref": "[1]"})):
            with self.subTest(name=name):
                self.assertEqual(self.check(name, **values).verdict, "allow")

    def test_unapproved_link_is_opened_by_address(self) -> None:
        action = self.check(CLICK, ref=1).action
        self.assertEqual((action["kind"], action["url"]), ("follow", "https://shop.example/k?id=1"))
        self.assertEqual(self.check(CLICK, "act", ref=1).action["kind"], "click")

    def test_acting_asks_with_the_exact_details(self) -> None:
        click = self.check(CLICK, ref=2)
        self.assertEqual(click.verdict, "ask")
        self.assertEqual(
            click.shown,
            {"site": "shop.example", "address": PAGE.address, "element": "button “Buy now”"},
        )
        fill = self.check(FILL, fields=[{"ref": 3, "text": "Ada"}, {"ref": 7, "text": "a@a.example"}], submit=True)
        self.assertEqual(fill.verdict, "ask")
        self.assertEqual(fill.shown["fields"][0], {"field": "text field “Name”", "text": "Ada"})
        self.assertEqual(fill.shown["sends_to"], "evil.example")
        self.assertEqual(fill.action["fields"][0]["expect"]["name"], "Name")
        self.assertEqual(self.check(CLICK, "act", ref=2).verdict, "allow")
        self.assertEqual(self.check(FILL, "act", ref=3, text="Ada").verdict, "allow")

    def test_private_fields_and_files_are_refused_in_every_mode(self) -> None:
        for mode in ("ask", "act"):
            for name, values in (
                (FILL, {"fields": [{"ref": 3, "text": "x"}, {"ref": 4, "text": "hunter2"}]}),
                (CLICK, {"ref": 4}),
                (CLICK, {"ref": 6}),
            ):
                with self.subTest(mode=mode, name=name):
                    self.assertEqual(self.check(name, mode, **values).verdict, "deny")
        self.assertIn(ASK_PERSON, self.check(CLICK, ref=4).reason)

    def test_local_addresses_ask_in_every_mode(self) -> None:
        for url in ("http://localhost:3000/", "http://127.0.0.1/", "http://[::1]/", "http://192.168.1.1/",
                    "http://printer/", "http://nas.local/", "http://rebind.example/", "http://2130706433/"):
            for mode in ("ask", "act"):
                with self.subTest(url=url, mode=mode):
                    checked = self.check(OPEN, mode, url=url)
                    self.assertEqual(checked.verdict, "ask")
                    self.assertTrue(checked.action["private"])
        self.assertEqual(self.check(CLICK, "act", ref=5).verdict, "ask")

    def test_staying_on_an_open_local_site_does_not_ask_again(self) -> None:
        self.driver.current = BrowserPage("http://localhost:3000/")
        self.assertEqual(self.check(OPEN, url="http://localhost:3000/next").verdict, "allow")
        self.assertEqual(self.check(OPEN, url="http://localhost:4000/").verdict, "ask")

    def test_only_web_addresses_open(self) -> None:
        for url in ("file:///etc/passwd", "javascript:alert(1)", "https://a@b.example/", "", None):
            with self.subTest(url=url):
                self.assertEqual(self.check(OPEN, "act", url=url).verdict, "deny")

    def test_text_a_bot_puts_in_an_address_asks(self) -> None:
        url = "https://a.example/?q=secret"
        self.assertEqual(self.check(OPEN, url=url).verdict, "ask")
        self.assertEqual(self.check(OPEN, url=url, owner=f"open {url}").verdict, "allow")
        self.assertEqual(self.check(OPEN, url="https://shop.example/k?id=1").verdict, "allow")
        self.assertEqual(self.check(OPEN, "act", url=url).verdict, "allow")
        # Nothing has been read yet, so nothing can leak.
        self.driver.current = None
        self.assertEqual(self.check(OPEN, url=url).verdict, "allow")
        self.assertEqual(self.check(OPEN, url=url, private=True).verdict, "ask")

    def test_stale_numbers_and_missing_pages_are_explained(self) -> None:
        self.assertIn(READ, self.check(CLICK, ref=99).reason)
        self.driver.current = None
        self.assertIn(OPEN, self.check(CLICK, ref=1).reason)
        self.driver.is_connected = False
        self.assertIn("not open", self.check(READ).reason)

    def test_bad_arguments_are_refused(self) -> None:
        for name, values in (
            (CLICK, {"ref": True}), (CLICK, {}), (FILL, {"fields": []}), (FILL, {"fields": "x"}),
            (FILL, {"fields": [{"ref": 3, "text": "a\u200bb"}]}), (FILL, {"fields": [{"ref": 2, "text": "x"}]}),
            (FILL, {"fields": [{"ref": 3}]}), (SCROLL, {"direction": "sideways"}), ("browser_eval", {}),
        ):
            with self.subTest(name=name, values=values):
                self.assertEqual(self.check(name, "act", **values).verdict, "deny")


class BridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = BotSettings(
            poll_seconds=0.01, browser_action_seconds=0.4, browser_client_seconds=0.3,
            browser_hold_seconds=5.0,
        )
        self.bridge = BrowserBridge(lambda: self.settings)
        self.stop = threading.Event()
        self.outcome: list[BrowserResult] = []

    def begin(self, **action) -> threading.Thread:
        thread = threading.Thread(
            target=lambda: self.outcome.append(
                self.bridge.perform("bot", action or {"kind": "read"}, self.stop)
            )
        )
        thread.start()
        self.addCleanup(thread.join, WAIT_SECONDS)
        return thread

    def finish(self, thread: threading.Thread) -> BrowserResult:
        thread.join(WAIT_SECONDS)
        self.assertFalse(thread.is_alive())
        return self.outcome[-1]

    def next(self, client="app", **values):
        return self.bridge.next(client, wait_seconds=values.pop("wait", 1.0), **values)

    def test_action_travels_to_the_app_and_back(self) -> None:
        self.next(wait=0)
        thread = self.begin(kind="open", url="https://a.example/")
        action = self.next()["action"]
        self.assertEqual((action["bot_id"], action["url"]), ("bot", "https://a.example/"))
        self.assertTrue(
            self.bridge.answer("app", action["id"], {
                "status": "done", "message": "Opened.",
                "page": {"address": "https://a.example/", "elements": {}},
            })
        )
        self.assertEqual(self.finish(thread).status, "done")
        self.assertEqual(self.bridge.page("bot").address, "https://a.example/")
        self.assertFalse(self.bridge.answer("app", action["id"], {"status": "done"}))

    def test_nothing_happens_without_the_app(self) -> None:
        self.assertFalse(self.bridge.connected())
        started = time.monotonic()
        self.assertEqual(self.finish(self.begin()).status, "error")
        self.assertLess(time.monotonic() - started, 1.0)

    def test_lost_action_is_sent_again_and_a_held_one_is_not(self) -> None:
        self.next(wait=0)
        thread = self.begin()
        first = self.next()["action"]
        self.assertIsNone(self.next(holding=[first["id"]], wait=0)["action"])
        self.assertEqual(self.next(holding=[], wait=0)["action"]["id"], first["id"])
        self.bridge.answer("app", first["id"], {"status": "done"})
        self.finish(thread)

    def test_action_is_not_repeated_by_another_app(self) -> None:
        self.next(wait=0)
        thread = self.begin()
        self.next()
        self.assertFalse(self.next("other", wait=0)["active"])
        time.sleep(0.35)
        self.next("other", wait=0)
        self.assertEqual(self.finish(thread).status, "unknown")
        self.assertIsNone(self.next("other", wait=0)["action"])

    def test_silent_app_times_out_as_unknown(self) -> None:
        self.next(wait=0)
        thread = self.begin()
        held = self.next()["action"]["id"]
        for _ in range(8):
            self.next(holding=[held], wait=0.1)
        self.assertEqual(self.finish(thread).status, "unknown")

    def test_waits_while_the_owner_has_the_browser(self) -> None:
        self.next(wait=0)
        thread = self.begin()
        action = self.next()["action"]
        self.bridge.answer("app", action["id"], {"status": "held"})
        for _ in range(6):
            self.assertIsNone(self.next(held_bots=["bot"], wait=0.1)["action"])
        again = self.next()["action"]
        self.assertEqual(again["id"], action["id"])
        self.bridge.answer("app", again["id"], {"status": "done"})
        result = self.finish(thread)
        self.assertEqual(result.status, "done")
        self.assertGreater(result.held_seconds, 0.4)

    def test_stopping_says_whether_it_may_have_happened(self) -> None:
        self.next(wait=0)
        self.next(held_bots=["bot"], wait=0)
        waiting = self.begin()
        time.sleep(0.05)
        self.stop.set()
        self.assertEqual(self.finish(waiting).status, "denied")
        self.stop.clear()
        delivered = self.begin()
        self.next()
        self.stop.set()
        self.assertEqual(self.finish(delivered).status, "unknown")

    def test_newer_request_ends_the_older_one_and_closing_ends_all(self) -> None:
        ended = []
        older = threading.Thread(target=lambda: ended.append(self.next(wait=5)))
        older.start()
        time.sleep(0.05)
        self.next(wait=0)
        older.join(1.0)
        newer = threading.Thread(target=lambda: ended.append(self.next(wait=5)))
        newer.start()
        time.sleep(0.05)
        self.bridge.close()
        newer.join(1.0)
        self.assertEqual(len(ended), 2)


class BotBrowserTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.store = SQLiteBotStore(self.root / "bots.sqlite3")
        self.addCleanup(self.store.close)
        self.driver = FakeDriver()
        self.replies: list[BotReply] = []
        self.prompts: list = []
        self.tools = GrantedBotTools(self.store, None, browser=self.driver)
        self.tools.browser_policy = BrowserPolicy(self.driver, resolver=resolver)
        self.service = BotService(
            self.store, self, self.tools, IdleInferenceGate(lambda: False, self.store.settings)
        )

    def complete(self, _bot, messages, tools, **values) -> BotReply:
        self.prompts.append((messages, tools, values))
        return self.replies.pop(0) if self.replies else BotReply("Done.")

    def bot(self, **values) -> BotConfig:
        return self.service.configure(
            {"name": "Shopper", "instructions": "Shop.", "model": "m", "browser": "ask", **values}
        )

    def say(self, bot, *calls):
        self.replies = [
            BotReply("", ({"id": "x", "function": {"name": name, "arguments": arguments}},))
            for name, arguments in calls
        ]
        self.service.send_message(bot.id, "go")
        return self.service.run_next()

    def results(self, run) -> list[str]:
        return [s.message["content"] for s in self.store.steps(run.id) if s.message["role"] == "tool"]

    def test_tools_appear_only_when_turned_on(self) -> None:
        names = lambda bot: {tool["function"]["name"] for tool in self.tools.definitions(bot)}
        bot = self.bot()
        self.assertIn(OPEN, names(bot))
        off = self.service.configure({"id": bot.id, "browser": "off"})
        self.assertNotIn(OPEN, names(off))
        call = {"id": "1", "function": {"name": READ, "arguments": {}}}
        self.assertEqual(self.tools.check(off, call).action, "deny")

    def test_page_text_is_labelled_and_rules_are_given(self) -> None:
        run = self.say(self.bot(), (READ, {}))
        self.assertEqual(run.state, "succeeded")
        self.assertIn("written by the site", self.results(run)[0])
        self.assertIn(BROWSER_RULES, self.prompts[0][0][0]["content"])

    def test_pressing_a_button_waits_for_approval_and_happens_once(self) -> None:
        run = self.say(self.bot(), (CLICK, {"ref": 2}))
        self.assertEqual(run.state, "waiting_approval")
        approval = self.service.approvals()[0]
        self.assertIn("“Buy now” on shop.example", self.service.events()[0][-1].body)
        self.service.decide(approval.id, approval.call_hash, "approve")
        self.assertEqual(self.service.run_next().state, "succeeded")
        self.assertEqual([action["kind"] for action in self.driver.actions], ["click"])

    def test_page_read_again_as_something_else_cancels_the_approval(self) -> None:
        run = self.say(self.bot(), (CLICK, {"ref": 2}))
        approval = self.service.approvals()[0]
        changed = {**PAGE.elements, 2: PAGE.elements[1]}
        self.driver.current = BrowserPage(PAGE.address, elements=changed)
        self.service.decide(approval.id, approval.call_hash, "approve")
        self.service.run_next()
        self.assertEqual(self.driver.actions, [])
        self.assertIn("does not cover", self.results(run)[0])

    def test_answer_counts_even_if_asking_is_no_longer_needed(self) -> None:
        for decision, expected in (("deny", []), ("approve", ["open"])):
            with self.subTest(decision=decision):
                self.driver.actions, self.driver.current = [], PAGE
                bot = self.bot(name=decision)
                self.say(bot, (OPEN, {"url": "https://a.example/?q=1"}))
                approval = self.service.approvals()[0]
                self.driver.current = None  # As after a restart of the server.
                self.service.decide(approval.id, approval.call_hash, decision)
                self.service.run_next()
                self.assertEqual([action["kind"] for action in self.driver.actions], expected)

    def test_asking_the_owner_parks_the_run_until_they_answer(self) -> None:
        for decision, text in (("approve", "says they are done"), ("deny", "declined")):
            with self.subTest(decision=decision):
                run = self.say(self.bot(name=decision, browser="act"), (ASK_PERSON, {"reason": "Sign in\u202e."}))
                self.assertEqual(run.state, "waiting_approval")
                approval = self.service.approvals()[0]
                self.assertEqual(approval.to_dict()["call"]["arguments"], {"reason": "Sign in."})
                self.assertIn("needs you in the browser", self.service.events()[0][-1].title)
                self.service.decide(approval.id, approval.call_hash, decision)
                self.assertEqual(self.service.run_next().state, "succeeded")
                self.assertIn(text, self.results(run)[0])

    def test_waiting_for_the_owner_does_not_use_up_the_time_limit(self) -> None:
        bot = self.bot(browser="act")
        self.driver.results = [BrowserResult("done", "", PAGE, held_seconds=1e6)]
        run = self.say(bot, (CLICK, {"ref": 2}))
        self.assertEqual(run.state, "succeeded")
        self.assertLess(self.store.run(run.id).active_seconds, 60)

    def test_limits_follow_the_browser_unless_changed(self) -> None:
        bot = self.bot()
        self.assertEqual(bot.budget, BROWSER_BUDGET)
        self.assertEqual(self.service.configure({"id": bot.id, "browser": "off"}).budget, BotBudget())
        custom = {**BotBudget().to_dict(), "max_steps": 5}
        self.assertEqual(self.bot(name="B", budget=custom).budget.max_steps, 5)

    def test_risky_combinations_are_reported(self) -> None:
        (self.root / "work").mkdir()
        reader = self.bot(name="Reader", file_root=str(self.root / "work"))
        self.assertTrue(self.service.warnings(reader))
        self.assertFalse(self.service.warnings(self.bot(name="Plain")))
        asker = self.bot(name="Asker", browser="off", web="allow", teammates=[reader.id])
        self.assertTrue(self.service.warnings(asker))

    def test_stored_bots_without_the_new_settings_still_load(self) -> None:
        old = BotConfig.from_dict({"name": "Old", "instructions": "x", "model": "m"})
        self.assertEqual((old.browser, old.thinking), ("off", "off"))
        for values in ({"browser": "always"}, {"thinking": "max"}):
            with self.assertRaises(ValueError):
                self.bot(name="Bad", **values)

    def test_endpoints_hand_out_and_collect_actions(self) -> None:
        bridge = self.service.browser = BrowserBridge(self.store.settings)
        endpoints = BotEndpoints(self.service)
        path = "/api/bots/browser/next"
        self.assertEqual(endpoints.get(path, {})[0], 404)
        self.assertEqual(endpoints.post(path, {})[0], 400)
        status, body = endpoints.post(path, {"client_id": "app", "wait_seconds": 0})
        self.assertEqual((status, body["active"], body["action"]), (200, True, None))
        self.assertTrue(bridge.connected())
        answer = {"client_id": "app", "action_id": "gone", "status": "done"}
        self.assertFalse(endpoints.post("/api/bots/browser/result", answer)[1]["accepted"])
        self.assertEqual(
            endpoints.post("/api/bots/browser/result", {**answer, "status": "maybe"})[0], 400
        )
        self.service.browser = None
        self.assertEqual(endpoints.post(path, {"client_id": "app"})[0], 404)

    def test_thinking_reaches_the_model_and_gets_its_own_room(self) -> None:
        self.say(self.bot(thinking="medium"))
        self.assertEqual(self.prompts[0][2]["max_tokens"], BotBudget().max_tokens_per_step + 2048)
        seen = []

        class Runtime:
            def ps(self):
                return []

            def run_operation(self, _id, _kind, _model, work, **_values):
                return work(threading.Event())

            def chat(self, _model, _messages, *, options, **_values):
                seen.append(options)
                return type("R", (), {"text": "hi", "tool_calls": (), "stats": {}, "done_reason": "stop"})()

        model = RuntimeBotModel(Runtime(), self.store.settings)
        for level in ("off", "low"):
            bot = self.bot(name=level, thinking=level)
            model.complete(bot, [{"role": "user", "content": "x"}], [], max_tokens=9,
                           cancel_event=threading.Event(), on_text=lambda _text: None)
        self.assertNotIn("_think", seen[0])
        self.assertEqual((seen[1]["_think"], seen[1]["_reasoning_strength"]), (True, "low"))


if __name__ == "__main__":
    unittest.main()
