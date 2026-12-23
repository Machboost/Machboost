from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest

from machboost.bot_api import BotEndpoints, is_bot_path
from machboost.bots import BotReply
from machboost.server import MachBoostHTTPServer, RuntimeManager
from machboost.team import TeamStore
from machboost.workspace import WorkspaceStore

WAIT_SECONDS = 10.0
TOKEN = "test-admin-token"
BOT = {"name": "Brief", "instructions": "Summarise.", "model": "test-model"}


class ReplyModel:
    def complete(self, *_args, **_values) -> BotReply:
        return BotReply("All clear.", tokens=3)


class BotAPITestCase(unittest.TestCase):
    team = False

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.teams = TeamStore(root / "team.sqlite3") if self.team else None
        self.server = MachBoostHTTPServer(
            ("127.0.0.1", 0),
            manager=RuntimeManager(loader=lambda _config: self.fail("no model may load")),
            workspace_store=WorkspaceStore(root / "workspaces"),
            team_store=self.teams,
            api_token=TOKEN if self.team else None,
            require_auth=self.team,
        )
        self.service = self.server.bots
        self.service.model = ReplyModel()
        self.service.update_settings({"idle_grace_seconds": 0})
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()

        def stop() -> None:
            self.server.shutdown()
            thread.join(WAIT_SECONDS)
            self.server.server_close()

        self.addCleanup(stop)

    def request(self, method: str, path: str, payload=None, *, token=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=WAIT_SECONDS)
        self.addCleanup(connection.close)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        body = None if payload is None else json.dumps(payload)
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())


class BotAPITests(BotAPITestCase):
    def create(self, **values) -> dict:
        status, body = self.request("POST", "/api/bots", {**BOT, **values})
        self.assertEqual(status, 201, body)
        return body["bot"]

    def test_create_update_list_and_delete(self) -> None:
        bot = self.create()

        status, body = self.request("POST", "/api/bots", {"id": bot["id"], "enabled": False})
        self.assertEqual((status, body["bot"]["enabled"]), (200, False))
        status, body = self.request("GET", "/api/bots")
        self.assertEqual((status, body["schema"]), (200, "machboost.bots.v1"))
        self.assertEqual([item["name"] for item in body["bots"]], ["Brief"])
        self.assertFalse(body["running"])

        self.assertEqual(self.request("POST", "/api/bots/delete", {"bot_id": bot["id"]})[0], 200)
        self.assertEqual(self.request("GET", "/api/bots")[1]["bots"], [])

    def test_run_history_and_detail(self) -> None:
        bot = self.create()
        status, body = self.request("POST", "/api/bots/run", {"bot_id": bot["id"]})
        run_id = body["run"]["id"]
        self.assertEqual((status, body["run"]["state"]), (202, "queued"))
        status, body = self.request("POST", "/api/bots/run", {"bot_id": bot["id"]})
        self.assertEqual((status, body["code"]), (409, "bot_active"))

        self.service.run_next()

        _, body = self.request("GET", f"/api/bots/runs/{run_id}")
        self.assertEqual((body["run"]["state"], body["run"]["result"]), ("succeeded", "All clear."))
        self.assertEqual(len(body["steps"]), 2)
        _, body = self.request("GET", f"/api/bots/runs?bot_id={bot['id']}&limit=1")
        self.assertEqual([run["id"] for run in body["runs"]], [run_id])
        _, body = self.request("POST", "/api/bots/cancel", {"run_id": run_id})
        self.assertFalse(body["cancelled"])

    def test_notes_settings_and_pause(self) -> None:
        bot = self.create()
        _, body = self.request("POST", "/api/bots/notes", {"bot_id": bot["id"], "content": "one"})
        note_id = body["note"]["id"]
        self.request(
            "POST", "/api/bots/notes", {"bot_id": bot["id"], "content": "two", "note_id": note_id}
        )
        _, body = self.request("GET", f"/api/bots/notes?bot_id={bot['id']}")
        self.assertEqual([note["content"] for note in body["notes"]], ["two"])
        self.assertEqual(
            self.request("POST", "/api/bots/notes/delete", {"note_id": note_id})[0], 200
        )

        _, body = self.request("POST", "/api/bots/settings", {"inference_policy": "shared"})
        self.assertEqual(body["settings"]["inference_policy"], "shared")
        self.assertEqual(self.request("POST", "/api/bots/pause", {})[0], 400)
        self.assertEqual(self.request("POST", "/api/bots/pause", {"paused": True})[0], 200)
        self.assertTrue(self.request("GET", "/api/bots")[1]["paused"])

    def test_memories_can_be_seen_changed_and_forgotten(self) -> None:
        bot = self.create()
        path, mine = "/api/bots/memory", {"bot_id": bot["id"]}
        status, body = self.request("POST", path, {**mine, "content": "My sister is Ana"})
        memory = body["memory"]
        self.assertEqual((status, memory["source"], memory["shared"]), (201, "typed", False))
        self.assertNotIn("vector", memory)

        _, body = self.request("POST", path, {
            "memory_id": memory["id"], "content": "My sister is Eva", "shared": True,
        })
        self.assertEqual((body["memory"]["content"], body["memory"]["shared"]),
                         ("My sister is Eva", True))
        _, body = self.request("POST", path, {"memory_id": memory["id"], "current": False})
        self.assertFalse(body["memory"]["current"])
        _, body = self.request("GET", f"{path}?bot_id={bot['id']}")
        self.assertEqual((len(body["memories"]), body["waiting"]), (1, 0))

        for payload, expected in (
            ({**mine, "content": "my password is sunflower"}, 400),
            ({**mine, "content": "x" * 1_001}, 400),
            ({**mine, "content": " "}, 400),
            ({**mine, "content": "x", "shared": "yes"}, 400),
            ({"memory_id": memory["id"], "content": None}, 400),
            ({"memory_id": "memory_missing", "content": "x"}, 404),
            ({"bot_id": "bot_missing", "content": "x"}, 404),
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.request("POST", path, payload)[0], expected)

        self.assertEqual(
            self.request("POST", f"{path}/delete", {"memory_id": memory["id"]})[0], 200
        )
        self.assertEqual(
            self.request("POST", f"{path}/delete", {"memory_id": memory["id"]})[0], 404
        )
        self.request("POST", path, {**mine, "content": "My sister is Ana"})
        self.request("POST", "/api/bots/messages/clear", mine)
        _, body = self.request("POST", f"{path}/forget", mine)
        self.assertEqual(body["forgotten"], 1)
        self.request("POST", path, {**mine, "content": "My sister is Ana"})
        self.request("POST", "/api/bots/messages/clear", {**mine, "forget": True})
        self.assertEqual(self.request("GET", f"{path}?bot_id={bot['id']}")[1]["memories"], [])

    def test_chats_share_a_memory_of_their_own(self) -> None:
        bot = self.create()
        path = "/api/bots/memory"
        _, body = self.request("POST", f"{path}/heard", {
            "content": "Remember that I park on level three", "model": "m",
        })
        self.assertTrue(body["heard"])
        for text in ("my password is sunflower", "word " * 3_000):
            _, body = self.request("POST", f"{path}/heard", {"content": text, "model": "m"})
            self.assertFalse(body["heard"])
        self.request("POST", path, {"bot_id": "chats", "content": "My sister is Ana"})
        self.request("POST", path, {"bot_id": bot["id"], "content": "My brother is Rui"})

        _, body = self.request("POST", f"{path}/recall", {"content": "Who is my sister?"})
        self.assertIn("My sister is Ana", body["reminder"])
        self.assertNotIn("Rui", body["reminder"])
        _, body = self.request("GET", f"{path}?bot_id=chats")
        self.assertEqual((len(body["memories"]), body["waiting"], body["enabled"]), (1, 1, True))
        self.request("POST", f"{path}/forget", {"bot_id": "chats"})
        _, body = self.request("GET", f"{path}?bot_id=chats")
        self.assertEqual((body["memories"], body["waiting"]), ([], 0))
        self.assertEqual(self.request("GET", f"{path}/recall?content=x")[0], 404)

    def test_conversation(self) -> None:
        bot = self.create()
        status, body = self.request(
            "POST", "/api/bots/message", {"bot_id": bot["id"], "content": "hello"}
        )
        self.assertEqual((status, body["run"]["trigger"]), (202, "message"))
        self.assertEqual(body["message"]["run_id"], body["run"]["id"])
        self.service.run_next()

        _, body = self.request("GET", f"/api/bots/messages?bot_id={bot['id']}&limit=10")

        self.assertEqual(
            [(item["role"], item["content"]) for item in body["messages"]],
            [("user", "hello"), ("bot", "All clear.")],
        )
        self.assertEqual(
            set(body["messages"][0]),
            {"id", "bot_id", "role", "sender", "content", "run_id", "created_at"},
        )
        _, body = self.request("POST", "/api/bots/messages/clear", {"bot_id": bot["id"]})
        self.assertEqual(body["status"], "success")
        _, body = self.request("GET", f"/api/bots/messages?bot_id={bot['id']}")
        self.assertEqual(body["messages"], [])

    def test_teammates_web_and_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            files = self.create(name="Files", file_root=folder)
        self.assertEqual(
            (files["teammates"], files["web"], files["notify"]), ([], "off", True)
        )
        status, body = self.request(
            "POST",
            "/api/bots",
            {**BOT, "web": "ask", "notify": False, "teammates": [files["id"]]},
        )
        self.assertEqual((status, len(body["warnings"])), (201, 1))
        _, overview = self.request("GET", "/api/bots")
        self.assertEqual([len(bot["warnings"]) for bot in overview["bots"]], [1, 0])

    def test_events_can_be_followed(self) -> None:
        bot = self.create()
        self.assertEqual(self.request("GET", "/api/bots/events")[1]["latest"], 0)
        self.service.run_now(bot["id"])
        self.service.run_next()
        _, body = self.request("GET", "/api/bots/events?after=0&limit=5")
        (event,) = body["events"]
        self.assertEqual((event["kind"], event["bot_name"]), ("finished", "Brief"))
        self.assertEqual(
            set(event),
            {"id", "kind", "bot_id", "bot_name", "run_id", "title", "body", "created_at"},
        )
        _, body = self.request("GET", f"/api/bots/events?after={body['latest']}")
        self.assertEqual(body["events"], [])

    def test_connector_catalog_only_lists(self) -> None:
        status, body = self.request("GET", "/api/connectors/catalog")
        self.assertEqual(status, 200)
        self.assertGreater(len(body["connectors"]), 0)
        self.assertEqual(self.server.extension_store.list_servers(), [])
        self.assertEqual(self.request("POST", "/api/connectors/catalog", {})[0], 404)

    def test_errors_have_useful_statuses(self) -> None:
        cases = [
            ("POST", "/api/bots/message", {"bot_id": "bot_missing", "content": "x"}, 404),
            ("POST", "/api/bots/message", {"bot_id": "bot_missing"}, 400),
            ("POST", "/api/bots/messages/clear", {}, 400),
            ("POST", "/api/bots", {**BOT, "web": "yes"}, 400),
            ("POST", "/api/bots", {**BOT, "teammates": ["bot_missing"]}, 400),
            ("GET", "/api/bots/messages", None, 400),
            ("GET", "/api/bots/messages?bot_id=bot_missing", None, 404),
            ("GET", "/api/bots/events?after=-1", None, 400),
            ("GET", "/api/bots/message?bot_id=x&content=y", None, 404),
            ("POST", "/api/bots", {"name": "x"}, 400),
            ("POST", "/api/bots", {**BOT, "id": "bot_missing"}, 404),
            ("POST", "/api/bots", {**BOT, "grants": [{"server_id": "s", "tool": "t"}]}, 502),
            ("POST", "/api/bots/run", {}, 400),
            ("POST", "/api/bots/run", {"bot_id": "bot_missing"}, 404),
            ("POST", "/api/bots/settings", {"nope": 1}, 400),
            ("POST", "/api/bots/unknown", {}, 404),
            ("GET", "/api/bots/unknown", None, 404),
            ("GET", "/api/bots/runs?limit=many", None, 400),
            ("GET", "/api/bots/runs?limit=0", None, 400),
            ("GET", "/api/bots/runs/run_missing", None, 404),
            ("GET", "/api/bots/notes", None, 400),
        ]
        for method, path, payload, expected in cases:
            with self.subTest(method=method, path=path):
                status, body = self.request(method, path, payload)
                self.assertEqual(status, expected, body)
                self.assertTrue(body["error"])

    def test_get_never_changes_state(self) -> None:
        bot = self.create()
        for action in ("delete", "run", "cancel", "pause", "approvals/resolve", "settings", "tools",
                       "memory/delete", "memory/forget", "messages/clear"):
            with self.subTest(action=action):
                path = f"/api/bots/{action}?bot_id={bot['id']}&paused=true"
                self.assertEqual(self.request("GET", path)[0], 404)
        overview = self.request("GET", "/api/bots")[1]
        self.assertFalse(overview["paused"])
        self.assertIsNone(overview["bots"][0]["status"]["last_run"])

    def test_approvals_are_listed_and_resolved(self) -> None:
        bot = self.create()
        run = self.service.run_now(bot["id"])
        store = self.service.store
        store.claim_next(0)
        store.request_approval(
            run.id, "call", {"bot_id": bot["id"], "tool": "t"}, now=0, expires_at=1e12
        )
        _, body = self.request("GET", "/api/bots/approvals")
        (approval,) = body["approvals"]
        self.assertEqual(approval["call"]["tool"], "t")
        answer = {"approval_id": approval["id"], "call_hash": "wrong", "decision": "approve"}

        status, body = self.request("POST", "/api/bots/approvals/resolve", answer)
        self.assertEqual((status, body["code"]), (409, "approval_mismatch"))
        answer["call_hash"] = approval["call_hash"]
        status, body = self.request("POST", "/api/bots/approvals/resolve", answer)
        self.assertEqual((status, body["approval"]["state"]), (200, "approved"))

    def test_tools_and_path_matching(self) -> None:
        status, body = self.request("POST", "/api/bots/tools", {})
        self.assertEqual((status, body["tools"], body["errors"]), (200, [], {}))
        self.assertTrue(is_bot_path("/api/bots/runs"))
        self.assertFalse(is_bot_path("/api/botstrap"))
        self.assertEqual(BotEndpoints(self.service).get("/api/bots/runs/", {})[0], 404)

    def test_shutdown_parks_bots_and_closes_the_store(self) -> None:
        self.create()
        self.assertTrue(self.service.start())
        self.assertTrue(self.request("GET", "/api/bots")[1]["running"])
        self.assertEqual(self.request("POST", "/api/shutdown", {})[0], 200)
        self.assertFalse(self.service.running)


class TeamBotAPITests(BotAPITestCase):
    team = True

    def test_only_administrators_reach_bots(self) -> None:
        member = self.teams.create_key(
            name="Member", scopes=("inference", "models:read")
        ).token
        for method, path, payload in (
            ("GET", "/api/bots", None),
            ("GET", "/api/bots/approvals", None),
            ("GET", "/api/bots/messages?bot_id=x", None),
            ("GET", "/api/bots/events", None),
            ("POST", "/api/bots/message", {"bot_id": "x", "content": "y"}),
            ("POST", "/api/bots", BOT),
            ("POST", "/api/bots/pause", {"paused": True}),
        ):
            with self.subTest(method=method, path=path):
                self.assertEqual(self.request(method, path, payload)[0], 401)
                self.assertEqual(self.request(method, path, payload, token=member)[0], 403)
        self.assertEqual(self.request("GET", "/api/bots", token=TOKEN)[0], 200)
        self.assertEqual(self.request("POST", "/api/bots", BOT, token=TOKEN)[0], 201)


if __name__ == "__main__":
    unittest.main()
