"""Pictures bots make, the image route, and who can reach either."""

from __future__ import annotations

import argparse
import base64
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
import threading
import unittest
from unittest import mock

from machboost.bot_images import MAKE_IMAGE, FileImageStore, ImageStoreLimits, ImageTools
from machboost.bots import BotConfig, BotConflict, BotNotFound, BotReply
from machboost.image_api import IMAGES_PATH
from machboost.image_cli import run_image
from machboost.image_engine import ImageStopped
from machboost.image_models import IMAGE_MODELS
from machboost.image_rules import SEXUAL, ImageRefused
from machboost.image_service import ImageProgress, ImageService, MadeImage
from tests import test_bot_api as api
from tests import test_bots as base

tool_reply = base.tool_reply
MODEL = IMAGE_MODELS["z-image-turbo"]
PNG = b"\x89PNG picture"


class FakeImages(ImageService):
    """The service with its limits and rules, but without a model or any memory checks."""

    def __init__(self, runtime) -> None:
        super().__init__(runtime)
        self.requests = []
        self.available = True
        self.during = lambda cancel_event: None

    def installed(self):
        return MODEL if self.available else None

    def choose(self, name):
        return MODEL

    def make(self, request, *, on_progress=lambda _: None, on_image=lambda *_: None,
             cancel_event=None, model=None, tenant=None):
        request = request.checked(self.limits)
        if self.rules.broken(request.prompt):
            raise ImageRefused(SEXUAL)
        self.requests.append(request)
        on_progress(ImageProgress(0, request.count, 1, 8))
        self.during(cancel_event)
        made = [
            MadeImage(PNG, request.seed or 77, request.width, request.height, 8, MODEL.name, 1.0)
            for _ in range(request.count)
        ]
        for index, image in enumerate(made):
            on_image(index, image)
        return made


class FakeRuntime:
    def run_operation(self, request_id, kind, model, callback, *, principal_id=None):
        self.last = (request_id, kind, model, principal_id)
        return callback(threading.Event())


class ToolTests(base.BotTestCase):
    def open(self) -> None:
        super().open()
        self.runtime = FakeRuntime()
        self.images = FakeImages(self.runtime)
        self.pictures = FileImageStore(self.path, limits=ImageStoreLimits(max_images_per_bot=3))
        self.tools = ImageTools(
            self.images,
            self.pictures,
            stopping=lambda run_id: self.service.stop_signal(run_id).is_set(),
            wall_clock=self.wall,
        )
        self.service.run_tools = (self.tools,)

    def draw(self, bot, *arguments):
        self.model.replies = [
            *(tool_reply(MAKE_IMAGE, item) for item in arguments), BotReply("Here you go.")
        ]
        run = self.run_bot(bot)
        return run, [step.message["content"] for step in self.tool_steps(run.id)]

    def offered(self):
        return [tool["function"]["name"] for tool in self.model.requests[-1]["tools"]]

    def test_pictures_are_off_until_the_owner_allows_them(self) -> None:
        self.assertFalse(BotConfig(name="a", instructions="b", model="c").images)
        bot = self.bot()
        _run, (answer,) = self.draw(bot, {"prompt": "a fox"})
        self.assertIn("may not make pictures", answer)
        self.assertNotIn(MAKE_IMAGE, self.offered())
        self.assertEqual(self.pictures.list(), [])

    def test_the_tool_needs_an_installed_model(self) -> None:
        self.images.available = False
        self.draw(self.bot(images=True))
        self.assertNotIn(MAKE_IMAGE, self.offered())

    def test_a_picture_is_kept_with_its_run(self) -> None:
        bot = self.bot(images=True)
        run, (answer,) = self.draw(bot, {"prompt": "a  fox", "shape": "wide"})
        (picture,) = self.pictures.list(bot.id)
        self.assertEqual((picture.prompt, picture.width, picture.run_id), ("a fox", 1216, run.id))
        self.assertEqual(self.pictures.png(picture.id), PNG)
        self.assertIn(picture.id, answer)
        # Bots give way to people, so the runtime has to know whose work this is.
        self.assertEqual(self.runtime.last[3], f"bot:{bot.id}")
        self.assertEqual(self.tools.jobs(), [])

    def test_changing_a_picture_keeps_its_seed_and_shape(self) -> None:
        bot = self.bot(images=True)
        self.draw(bot, {"prompt": "a fox", "shape": "tall"})
        (picture,) = self.pictures.list(bot.id)
        self.draw(bot, {"prompt": "a red fox", "image_id": picture.id})
        request = self.images.requests[-1]
        self.assertEqual((request.seed, request.height), (77, 1216))

    def test_a_model_sees_the_whole_latest_description(self) -> None:
        bot = self.bot(images=True)
        prompt = "a fox in the snow, " + "soft light, " * 20 + "watercolor"
        self.draw(bot, {"prompt": prompt})
        self.draw(bot, {"prompt": prompt[:80] + "..."})
        (tool,) = [
            tool["function"] for tool in self.model.requests[-1]["tools"]
            if tool["function"]["name"] == MAKE_IMAGE
        ]
        self.assertIn(prompt, tool["parameters"]["properties"]["image_id"]["description"])
        # Repeating the start of it is a mistake that would only cost a minute.
        self.assertEqual(len(self.images.requests), 1)

    def test_another_bots_picture_cannot_be_used(self) -> None:
        first, second = self.bot(images=True), self.bot(name="Other", images=True)
        self.draw(first, {"prompt": "a fox", "shape": "tall"})
        self.draw(second, {"prompt": "an owl", "image_id": self.pictures.list(first.id)[0].id})
        self.assertIsNone(self.images.requests[-1].seed)
        self.assertEqual(self.images.requests[-1].height, 1024)

    def test_refusals_and_bad_arguments_reach_the_model_as_text(self) -> None:
        bot = self.bot(images=True)
        _run, answers = self.draw(bot, {"prompt": "nude woman"}, {"prompt": 5}, {"shape": "wide"})
        self.assertIn("does not make sexual images", answers[0])
        self.assertIn("prompt is required", answers[1])
        self.assertIn("prompt is required", answers[2])
        self.assertEqual(self.pictures.list(), [])

    def test_limits_are_checked_before_any_work(self) -> None:
        bot = self.bot(images=True)
        self.draw(bot, *({"prompt": f"fox {index}"} for index in range(4)))
        self.assertEqual(len(self.images.requests), 3)
        self.assertEqual(len(self.pictures.list()), 3)

    def test_a_cancelled_run_stops_its_picture(self) -> None:
        bot = self.bot(images=True)
        seen = []

        def cancel(cancel_event):
            seen.append(cancel_event.is_set())
            (run,) = self.service.store.active_runs(bot.id)
            self.service.cancel(run.id)
            seen.append(cancel_event.is_set())

        self.images.during = cancel
        self.draw(bot, {"prompt": "a fox"})
        self.assertEqual(seen, [False, True])

    def test_deleting_a_bot_deletes_its_files_only(self) -> None:
        first, second = self.bot(images=True), self.bot(name="Other", images=True)
        self.draw(first, {"prompt": "a fox"})
        self.draw(second, {"prompt": "an owl"})
        note = self.pictures.folder / "keep.txt"
        note.write_text("mine")
        self.service.delete(first.id)
        self.assertEqual(
            {file.name for file in self.pictures.folder.iterdir()},
            {"keep.txt", f"{self.pictures.list(second.id)[0].id}.png"},
        )

    def test_files_are_private_and_paths_are_never_taken_from_requests(self) -> None:
        bot = self.bot(images=True)
        self.draw(bot, {"prompt": "a fox"})
        (picture,) = self.pictures.list()
        file = self.pictures.folder / f"{picture.id}.png"
        self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        (Path(self.path).parent / "secret.png").write_bytes(b"secret")
        for name in ("../secret", "%2e%2e/secret", "", f"{picture.id}.png"):
            with self.assertRaises(BotNotFound):
                self.pictures.png(name)

    def test_a_full_disk_budget_is_reported(self) -> None:
        self.pictures.limits = ImageStoreLimits(max_total_bytes=1)
        bot = self.bot(images=True)
        self.draw(bot, {"prompt": "a fox"})
        with self.assertRaises(BotConflict):
            self.pictures.check_room(bot.id)


class RouteTests(api.BotAPITestCase):
    def setUp(self) -> None:
        super().setUp()
        self.images = FakeImages(self.server.manager)
        self.server.images = self.images
        self.tools = next(tools for tools in self.service.run_tools if isinstance(tools, ImageTools))
        self.tools.images = self.images

    def picture(self):
        status, body = self.request("POST", "/api/bots", {**api.BOT, "images": True})
        self.assertEqual(status, 201, body)
        image = MadeImage(PNG, 5, 832, 1216, 8, MODEL.name, 1.0)
        return self.tools.store.save(body["bot"]["id"], "run_1", "a fox", image, now=1.0)

    def raw(self, method, path, payload=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        self.addCleanup(connection.close)
        body = None if payload is None else json.dumps(payload)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type"), response.read().decode()

    def test_openai_shape(self) -> None:
        status, body = self.request("POST", IMAGES_PATH, {"prompt": "a fox", "n": 2, "size": "512x512"})
        self.assertEqual((status, body["size"], len(body["data"])), (200, "512x512", 2))
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]), PNG)

    def test_errors_come_before_a_stream(self) -> None:
        for payload, code in (
            ({"prompt": "nude"}, "image_refused"), ({"prompt": ""}, None), ({"prompt": "x", "n": 9}, None),
        ):
            status, body = self.request("POST", IMAGES_PATH, {**payload, "stream": True})
            self.assertEqual(status, 400, body)
            if code:
                self.assertIn(code, json.dumps(body))
        self.assertEqual(self.images.requests, [])

    def test_the_command_line_shows_a_refusal_in_words(self) -> None:
        errors = StringIO()
        args = argparse.Namespace(
            prompt="nude", output=Path("unused-picture.png"), count=1, model=None, size="square",
            steps=None, seed=None, json=False, timeout=10,
            endpoint=f"http://127.0.0.1:{self.server.server_address[1]}",
        )
        with mock.patch.dict("os.environ", {"MACHBOOST_API_TOKEN": api.TOKEN}):
            self.assertEqual(run_image(args, error_stream=errors), 2)
        self.assertIn("error: MachBoost does not make sexual images.", errors.getvalue())

    def test_streams_as_events_or_lines(self) -> None:
        payload = {"prompt": "a fox", "stream": True}
        _status, kind, text = self.raw("POST", IMAGES_PATH, payload)
        self.assertEqual(kind, "text/event-stream")
        self.assertIn("event: image_generation.progress", text)
        self.assertIn("event: image_generation.completed", text)
        _status, kind, text = self.raw(
            "POST", IMAGES_PATH, payload, {"Accept": "application/x-ndjson"}
        )
        events = [json.loads(line)["type"] for line in text.splitlines()]
        self.assertEqual(events, ["image_generation.progress", "image_generation.completed"])

    def test_a_problem_during_a_stream_is_an_event(self) -> None:
        def fail(_cancel_event):
            raise RuntimeError("the picture could not be made")

        self.images.during = fail
        _status, _kind, text = self.raw("POST", IMAGES_PATH, {"prompt": "a fox", "stream": True})
        self.assertIn("event: error", text)

    def test_a_stopped_stream_says_so(self) -> None:
        def stop(_cancel_event):
            raise ImageStopped

        self.images.during = stop
        _status, _kind, text = self.raw("POST", IMAGES_PATH, {"prompt": "a fox", "stream": True})
        self.assertIn('"code":"request_cancelled"', text)

    def test_cancelling_reaches_the_picture(self) -> None:
        started, seen = threading.Event(), []

        def wait(cancel_event):
            started.set()
            for _ in range(100):
                if cancel_event.is_set():
                    break
                threading.Event().wait(0.05)
            seen.append(cancel_event.is_set())

        self.images.during = wait
        worker = threading.Thread(
            target=self.raw, args=("POST", IMAGES_PATH, {"prompt": "x", "request_id": "image-1"})
        )
        worker.start()
        self.assertTrue(started.wait(5))
        status, body = self.request("POST", "/api/cancel", {"request_id": "image-1"})
        worker.join(10)
        self.assertEqual((status, body["cancelled"], seen), (202, True, [True]))

    def test_pictures_are_listed_shown_remade_and_deleted(self) -> None:
        picture = self.picture()
        status, body = self.request("GET", f"/api/bots/images?bot_id={picture.bot_id}")
        self.assertEqual((status, body["images"][0]["id"], body["making"]), (200, picture.id, []))
        status, body = self.request("GET", f"/api/bots/images/{picture.id}")
        self.assertEqual((status, base64.b64decode(body["png"])), (200, PNG))
        status, body = self.request(
            "POST", "/api/bots/images/again",
            {"image_id": picture.id, "prompt": "a red fox", "keep_seed": True},
        )
        self.assertEqual((status, body["image"]["run_id"]), (201, "run_1"))
        self.assertEqual((self.images.requests[-1].seed, self.images.requests[-1].width), (5, 832))
        status, body = self.request("POST", "/api/bots/images/again", {"image_id": picture.id, "prompt": "nude"})
        self.assertEqual((status, body["code"]), (400, "image_refused"))
        status, _ = self.request("POST", "/api/bots/images/delete", {"image_id": picture.id})
        self.assertEqual(status, 200)
        self.assertEqual(self.request("GET", f"/api/bots/images/{picture.id}")[0], 404)

    def test_get_changes_nothing(self) -> None:
        picture = self.picture()
        for path in (IMAGES_PATH, "/api/bots/images/again", "/api/bots/images/delete"):
            self.assertEqual(self.request("GET", f"{path}?image_id={picture.id}&prompt=x")[0], 404)
        self.assertEqual(len(self.tools.store.list()), 1)
        self.assertEqual(self.images.requests, [])

    def test_other_sites_are_kept_out(self) -> None:
        picture = self.picture()
        evil = {"Origin": "https://evil.example"}
        for method, path in (
            ("POST", IMAGES_PATH), ("POST", "/api/bots/images/again"), ("POST", "/api/bots/images/delete"),
            ("GET", "/api/bots/images"), ("GET", f"/api/bots/images/{picture.id}"),
        ):
            payload = {"prompt": "x", "image_id": picture.id} if method == "POST" else None
            self.assertEqual(self.raw(method, path, payload, evil)[0], 403, path)
        self.assertEqual(self.images.requests, [])


class TeamRouteTests(RouteTests):
    """With keys, bots' pictures belong to the administrator."""

    team = True

    def request(self, method, path, payload=None, *, token=api.TOKEN):
        return super().request(method, path, payload, token=token)

    def raw(self, method, path, payload=None, headers=None):
        return super().raw(
            method, path, payload, {"Authorization": f"Bearer {api.TOKEN}", **(headers or {})}
        )

    # A key proves the request is wanted, wherever it comes from.
    test_other_sites_are_kept_out = None

    def test_keys_decide_who_may_make_and_see_pictures(self) -> None:
        picture = self.picture()
        for token in ("", "wrong"):
            self.assertEqual(self.request("POST", IMAGES_PATH, {"prompt": "x"}, token=token)[0], 401)
        made = self.teams.create_key(name="Guest", scopes=("inference",), allowed_models=("other",))
        guest = made.token
        self.assertEqual(self.request("POST", IMAGES_PATH, {"prompt": "x"}, token=guest)[0], 403)
        self.assertEqual(self.request("GET", "/api/bots/images", token=guest)[0], 403)
        self.assertEqual(self.request("GET", f"/api/bots/images/{picture.id}", token=guest)[0], 403)
        self.assertEqual(self.images.requests, [])


if __name__ == "__main__":
    unittest.main()
