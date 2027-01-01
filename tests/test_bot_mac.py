from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import tempfile
import threading
import unittest

from machboost.bot_api import BotEndpoints
from machboost.bot_browser import BrowserResult
from machboost.bot_mac import (
    APPS,
    KEYS,
    MAC_RULES,
    MENU,
    OPEN,
    PRESS,
    READ,
    SCROLL,
    TYPE,
    WAIT,
    MacBridge,
    MacElement,
    MacPolicy,
    MacScreen,
    MacTools,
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
    SQLiteBotStore,
)
from machboost.mac_apps import BLOCKED_APPS, is_blocked_app

NOTES = {"id": "com.apple.Notes", "name": "Notes"}
MAIL = {"id": "com.apple.mail", "name": "Mail"}
TERMINAL = {"id": "com.apple.Terminal", "name": "Terminal"}


def element(role, name, kind, **values):
    return {"role": role, "name": name, "kind": kind, "protected": False, "web": False, **values}


SCREEN = MacScreen.from_dict(
    {
        "app": "com.apple.Notes",
        "name": "Notes",
        "window": "All iCloud",
        "text": "[1] button “New Note”",
        "elements": {
            "1": element("button", "New Note", "button"),
            "2": element("button", "Send\u202e", "button"),
            "3": element("text field", "Search", "field"),
            "4": element("password field", "Password", "field", protected=True),
            "5": element("text area", "Note", "area"),
            "6": element("button", "", "button"),
            "7": element("row", "Delete the old order", "row"),
            "8": element("button", "Like", "button", web=True),
            "9": element("button", "Löschen", "button"),
            "10": element("text area", "Terminal 1, zsh", "area"),
            "11": {"role": "button", "name": "Old app", "kind": "button"},
        },
    }
)
APP_LIST = MacScreen.from_dict({"apps": [{**MAIL, "open": True}, {**TERMINAL, "open": False}, NOTES]})
BOT = BotConfig("Helper", "Help.", "m", id="bot", mac="ask", mac_apps=(NOTES,))


class FakeDriver:
    def __init__(self, screen=SCREEN) -> None:
        self.screen = screen
        self.is_connected = True
        self.apps = APP_LIST
        self.actions: list[dict] = []

    def connected(self) -> bool:
        return self.is_connected

    def page(self, _bot_id):
        return self.screen

    def perform(self, _bot_id, action, _cancel_event) -> BrowserResult:
        self.actions.append(action)
        page = self.apps if action["kind"] == "apps" else self.screen
        listed = action["kind"] == "menu" and len(action["path"]) == 1
        return BrowserResult("done", "“File” has: New Note, Close." if listed else "", page)

    def forget(self, _bot_id) -> None: ...

    def close(self) -> None: ...


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.driver = FakeDriver()
        self.policy = MacPolicy(self.driver)

    def check(self, name, mode="ask", **arguments):
        return self.policy.check(replace(BOT, mac=mode), name, arguments)

    def test_looking_never_asks_and_acting_always_does(self) -> None:
        for name, values in (
            (APPS, {}), (READ, {}), (WAIT, {"seconds": "3"}), (SCROLL, {"direction": "down"}),
            (OPEN, {"app": "notes"}), (MENU, {"menu": "File"}),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.check(name, **values).verdict, "allow")
        for name, values in (
            (PRESS, {"ref": 1}), (PRESS, {"ref": 7}), (TYPE, {"ref": 3, "text": "x"}),
            (MENU, {"menu": "File", "item": "New Note"}), (KEYS, {"keys": "cmd+n"}), (KEYS, {"keys": "down"}),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.check(name, **values).verdict, "ask")

    def test_approval_shows_the_app_the_control_and_the_exact_text(self) -> None:
        checked = self.check(TYPE, ref="[5]", text="Milk\nEggs")
        self.assertEqual(checked.shown, {
            "app": "Notes", "window": "All iCloud", "control": "text area “Note”",
            "text": "Milk\nEggs", "replaces": False,
        })
        self.assertEqual(checked.action, {
            "app": "com.apple.Notes", "kind": "type", "ref": 5, "text": "Milk\nEggs", "replace": False,
            "expect": {"window": "All iCloud", "role": "text area", "name": "Note"},
        })
        self.assertEqual(self.check(PRESS, ref=2).shown["control"], "button “Send”")

    def test_acting_alone_still_asks_when_it_matters(self) -> None:
        for name, values in (
            (PRESS, {"ref": 2}), (PRESS, {"ref": 6}), (PRESS, {"ref": 8}), (PRESS, {"ref": 9}),
            (TYPE, {"ref": 5, "text": "x", "replace": True}),
            (MENU, {"menu": "File > Move to Trash"}), (MENU, {"menu": "Datei", "item": "Löschen"}),
            (KEYS, {"keys": "return"}), (KEYS, {"keys": "cmd+delete"}), (KEYS, {"keys": "Cmd+Shift+D"}),
            (KEYS, {"keys": "cmd+v"}), (KEYS, {"keys": "space"}),
        ):
            with self.subTest(name=name, values=values):
                self.assertEqual(self.check(name, "act", **values).verdict, "ask")
        for name, values in (
            (PRESS, {"ref": 1}), (PRESS, {"ref": 7}), (TYPE, {"ref": 5, "text": "x"}),
            (TYPE, {"ref": 3, "text": "x"}), (MENU, {"menu": "File", "item": "New Note"}), (KEYS, {"keys": "⌘N"}),
        ):
            with self.subTest(name=name, values=values):
                self.assertEqual(self.check(name, "act", **values).verdict, "allow")

    def test_every_button_that_reaches_others_costs_or_deletes_asks(self) -> None:
        for label in (
            "Send", "Send Later", "Reply All", "Buy Now", "Place Order", "Pay $20", "Delete…",
            "Don’t Save", "Move to Trash", "Empty Bin", "OK", "Yes", "Continue", "Confirm", "Share",
            "Checkout", "Check Out", "Erase All", "Sign Out", "Quit Mail", "Post", "Allow", "…", "→",
            "Place Bid", "GET", "Start Free Trial", "Withdraw", "Wipe Disk", "Turn Off", "Se\u200bnd", "Ｓｅｎｄ",
        ):
            with self.subTest(label=label):
                self.driver.screen = replace(
                    SCREEN, elements={1: MacElement.from_dict(element("button", label, "button"))}
                )
                self.assertEqual(self.check(PRESS, "act", ref=1).verdict, "ask")

    def test_private_things_are_refused_in_every_mode(self) -> None:
        for mode in ("ask", "act"):
            for name, values in (
                (TYPE, {"ref": 4, "text": "x"}), (PRESS, {"ref": 4}), (PRESS, {"ref": 11}),
                (TYPE, {"ref": 10, "text": "ls"}), (MENU, {"menu": "Apple", "item": "Shut Down…"}),
                (MENU, {"menu": "Notes", "item": "Services > New Terminal at Folder"}),
                (KEYS, {"keys": "cmd+space"}), (KEYS, {"keys": "cmd+tab"}), (KEYS, {"keys": "ctrl+cmd+q"}),
            ):
                with self.subTest(mode=mode, name=name, values=values):
                    self.assertEqual(self.check(name, mode, **values).verdict, "deny")

    def test_only_listed_apps_are_used(self) -> None:
        self.driver.screen = replace(SCREEN, app="com.apple.mail", name="Mail")
        for name, values in ((READ, {}), (PRESS, {"ref": 1}), (KEYS, {"keys": "tab"}), (WAIT, {})):
            with self.subTest(name=name):
                self.assertEqual(self.check(name, "act", **values).verdict, "deny")
        self.driver.screen = APP_LIST
        self.assertEqual(self.check(OPEN, app="Mail").shown, {"app": "Mail", "adds": "com.apple.mail"})
        self.assertEqual(self.check(OPEN, app="Mail").verdict, "ask")
        alone = self.check(OPEN, "act", app="Mail")
        self.assertEqual((alone.verdict, alone.shown["acts"]), ("ask", True))
        self.assertIn("no bot may use Terminal", self.check(OPEN, app="Terminal").reason)
        self.assertEqual(self.check(OPEN, app="Photoshop").verdict, "deny")

    def test_an_app_is_looked_up_without_listing_the_apps_first(self) -> None:
        self.driver.apps = MacScreen.from_dict({"apps": [
            {"id": "com.openai.chat", "name": "ChatGPT"}, {"id": "com.google.Chrome", "name": "Google Chrome"},
            {"id": "com.microsoft.Word", "name": "Microsoft Word"}, {"id": "com.microsoft.Excel", "name": "Microsoft Excel"},
            TERMINAL,
        ]})
        for mode in ("ask", "act"):
            for said, found in (("chatgpt", "ChatGPT"), ("ChatGPT app", "ChatGPT"), ("Chrome", "Google Chrome")):
                with self.subTest(mode=mode, said=said):
                    checked = self.check(OPEN, mode, app=said)
                    self.assertEqual((checked.verdict, checked.shown["app"]), ("ask", found))
        # A Mac that cannot list its apps says why, not that the app is missing.
        self.driver.perform = lambda *_: BrowserResult("error", "The screen is locked.", None)
        self.assertEqual(self.check(OPEN, "act", app="ChatGPT").reason, "The screen is locked.")
        del self.driver.perform
        # Two apps fit, so the owner is not asked about a guess.
        self.assertIn("no app called Microsoft", self.check(OPEN, "act", app="Microsoft").reason)
        self.assertIn("no bot may use Terminal", self.check(OPEN, "act", app="Terminal").reason)

    def test_blocked_app_stays_blocked_however_it_got_listed(self) -> None:
        terminal = {"id": "com.apple.Terminal", "name": "Notes"}
        with self.assertRaises(ValueError):
            replace(BOT, mac_apps=(terminal,))
        self.driver.screen = replace(SCREEN, app="com.apple.Terminal")
        self.assertEqual(self.check(READ).verdict, "deny")
        for app_id in ("COM.APPLE.TERMINAL", "com.1password.1password", "io.machboost.MachBoost",
                       "com.apple.systempreferences", "dev.warp.Warp-Stable", "com.apple.SecurityAgent"):
            with self.subTest(app_id=app_id):
                self.assertTrue(is_blocked_app(app_id))
        self.assertFalse(is_blocked_app("com.apple.TerminalNotes"))

    def test_app_keeps_the_same_list_of_blocked_apps(self) -> None:
        source = Path(__file__).parents[1] / "apps/macos/MachBoost/MacDriver.swift"
        listed = re.search(r"static let blocked = \[(.*?)\]", source.read_text(), re.DOTALL)
        self.assertEqual(tuple(re.findall(r'"([^"]+)"', listed.group(1))), BLOCKED_APPS)

    def test_bad_arguments_are_refused(self) -> None:
        for name, values in (
            (PRESS, {}), (PRESS, {"ref": 99}), (PRESS, {"ref": True}), (TYPE, {"ref": 1, "text": "x"}),
            (TYPE, {"ref": 5}), (TYPE, {"ref": 5, "text": "a\u200bb"}), (TYPE, {"ref": 3, "text": "a\nb"}),
            (MENU, {}), (MENU, {"menu": ""}), (MENU, {"item": "New"}), (MENU, {"menu": ["File"]}), (MENU, {"menu": "a>b>c>d>e>f"}), (MENU, {"menu": "File", "item": ">"}),
            (KEYS, {}), (KEYS, {"keys": "a"}), (KEYS, {"keys": "cmd+a+b"}), (KEYS, {"keys": "cmd"}),
            (KEYS, {"keys": "hello world"}), (SCROLL, {"direction": "sideways"}), (OPEN, {}),
        ):
            with self.subTest(name=name, values=values):
                self.assertEqual(self.check(name, "act", **values).verdict, "deny")

    def test_nothing_works_without_a_window_or_the_app(self) -> None:
        self.driver.screen = None
        self.assertIn(OPEN, self.check(PRESS, ref=1).reason)
        self.driver.is_connected = False
        self.assertIn("not open", self.check(READ).reason)
        self.assertEqual(self.check(READ, "off").verdict, "deny")


class BotMacTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = SQLiteBotStore(Path(temporary.name).resolve() / "bots.sqlite3")
        self.addCleanup(self.store.close)
        self.driver = FakeDriver()
        self.replies: list[BotReply] = []
        self.prompts: list = []
        self.service = BotService(
            self.store, self, GrantedBotTools(self.store, None),
            IdleInferenceGate(lambda: False, self.store.settings),
        )
        self.service.run_tools = (MacTools(self.service, self.driver),)

    def complete(self, _bot, messages, tools, **_values) -> BotReply:
        self.prompts.append((messages, {tool["function"]["name"] for tool in tools}))
        return self.replies.pop(0) if self.replies else BotReply("Done.")

    def bot(self, **values) -> BotConfig:
        return self.service.configure(
            {"name": "Helper", "instructions": "Help.", "model": "m", "mac": "ask", "mac_apps": [NOTES], **values}
        )

    def say(self, bot, *calls):
        self.replies = [
            BotReply("", ({"id": "x", "function": {"name": name, "arguments": arguments}},))
            for name, arguments in calls
        ]
        self.service.send_message(bot.id, "go")
        return self.service.run_next()

    def answer(self, decision="approve"):
        approval = self.service.approvals()[0]
        self.service.decide(approval.id, approval.call_hash, decision)
        return self.service.run_next()

    def results(self, run) -> list[str]:
        return [s.message["content"] for s in self.store.steps(run.id) if s.message["role"] == "tool"]

    def test_tools_and_rules_appear_only_when_turned_on(self) -> None:
        self.say(self.bot())
        self.assertIn(OPEN, self.prompts[-1][1])
        self.assertIn(MAC_RULES, self.prompts[-1][0][0]["content"])
        self.say(self.bot(name="Plain", mac="off"))
        self.assertNotIn(OPEN, self.prompts[-1][1])
        self.assertNotIn(MAC_RULES, self.prompts[-1][0][0]["content"])
        run = self.say(self.bot(name="Sneaky", mac="off"), (PRESS, {"ref": 1}))
        self.assertIn("Denied", self.results(run)[0])
        self.assertEqual(self.driver.actions, [])

    def test_press_waits_for_approval_and_happens_once(self) -> None:
        run = self.say(self.bot(), (PRESS, {"ref": 1}))
        self.assertEqual(run.state, "waiting_approval")
        self.assertIn("press button “New Note” in Notes", self.service.events()[0][-1].body)
        self.assertEqual(self.answer().state, "succeeded")
        self.assertEqual([action["kind"] for action in self.driver.actions], ["press"])
        self.assertIn("not by your owner", self.results(run)[0])

    def test_approval_does_not_cover_a_changed_window(self) -> None:
        run = self.say(self.bot(), (PRESS, {"ref": 1}))
        self.driver.screen = replace(SCREEN, window="Private")
        self.answer()
        self.assertEqual(self.driver.actions, [])
        self.assertIn("does not cover", self.results(run)[0])

    def test_owner_can_allow_an_app_when_asked_and_only_that_one(self) -> None:
        bot = self.bot()
        self.driver.screen = APP_LIST
        self.say(bot, (OPEN, {"app": "Mail"}))
        self.assertEqual(self.store.get(bot.id).mac_apps, bot.mac_apps)
        self.answer("deny")
        self.assertEqual(self.store.get(bot.id).mac_apps, bot.mac_apps)
        self.say(bot, (OPEN, {"app": "Mail"}))
        self.answer()
        self.assertEqual([app.id for app in self.store.get(bot.id).mac_apps], [NOTES["id"], MAIL["id"]])

    def test_app_list_leaves_out_what_no_bot_may_use(self) -> None:
        text = self.results(self.say(self.bot(), (APPS, {})))[0]
        self.assertIn("you may use: Notes", text)
        self.assertIn("Mail", text)
        self.assertNotIn("Terminal", text)

    def test_listing_a_menu_says_how_to_choose_from_it(self) -> None:
        text = self.results(self.say(self.bot(), (MENU, {"menu": "File"})))[0]
        self.assertTrue(text.endswith('with menu “File” and the item\'s name.'), text)
        self.assertGreater(text.index("has: New Note"), text.index("[1] button"))
        chosen = self.results(self.say(self.bot(name="B", mac="act"), (MENU, {"menu": "File", "item": "New Note"})))[0]
        self.assertNotIn("Nothing was chosen", chosen)

    def test_settings_survive_older_apps_and_stored_bots(self) -> None:
        old = BotConfig.from_dict({"name": "Old", "instructions": "x", "model": "m"})
        self.assertEqual((old.mac, old.mac_apps), ("off", ()))
        bot = self.bot()
        saved = self.service.configure({"id": bot.id, "name": "Renamed"})
        self.assertEqual((saved.mac, saved.mac_apps), (bot.mac, bot.mac_apps))
        self.assertEqual(self.store.get(bot.id).to_dict()["mac_apps"], [NOTES])
        for values in ({"mac": "always"}, {"mac_apps": [TERMINAL]}, {"mac_apps": ["Notes"]},
                       {"mac_apps": [NOTES, NOTES]}, {"mac_apps": [{"id": "../x", "name": "x"}]}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.bot(name="Bad", **values)

    def test_limits_and_warnings_follow_mac_access(self) -> None:
        bot = self.bot(browser="ask")
        self.assertEqual(bot.budget, BROWSER_BUDGET)
        self.assertTrue(self.service.warnings(bot))
        off = self.service.configure({"id": bot.id, "browser": "off", "mac": "off"})
        self.assertEqual(off.budget, BotBudget())

    def test_actions_are_handed_out_only_by_post(self) -> None:
        settings = BotSettings(poll_seconds=0.01)
        bridge = MacBridge(lambda: settings)
        self.service.run_tools = (MacTools(self.service, bridge),)
        endpoints = BotEndpoints(self.service)
        path = "/api/bots/mac/next"
        self.assertEqual(endpoints.get(path, {})[0], 404)
        self.assertEqual(endpoints.post(path, {})[0], 400)
        endpoints.post(path, {"client_id": "app", "wait_seconds": 0})
        done: list[BrowserResult] = []
        action = {"kind": "read", "app": NOTES["id"]}
        thread = threading.Thread(
            target=lambda: done.append(bridge.perform("bot", action, threading.Event()))
        )
        thread.start()
        sent = endpoints.post(path, {"client_id": "app", "wait_seconds": 2})[1]["action"]
        self.assertEqual((sent["kind"], sent["app"]), ("read", NOTES["id"]))
        answer = {
            "client_id": "app", "action_id": sent["id"], "status": "done",
            "page": {"app": NOTES["id"], "name": "Notes", "elements": {}},
        }
        self.assertEqual(endpoints.post("/api/bots/mac/result", {**answer, "page": {"elements": []}})[0], 200)
        thread.join(5)
        self.assertEqual(done[0].status, "done")
        self.assertEqual(endpoints.post("/api/bots/mac/result", {**answer, "page": 5})[0], 400)
        self.service.close()
        self.assertFalse(bridge.connected())


if __name__ == "__main__":
    unittest.main()
