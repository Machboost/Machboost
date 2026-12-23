"""HTTP surface for local bots, independent of the request handler."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from .bot_browser import BrowserBridge
from .bots import (
    BotError,
    BotNotFound,
    BotService,
    GrantedBotTools,
    IdleInferenceGate,
    RuntimeBotModel,
    SQLiteBotStore,
    interactive_activity,
)

BOT_PATH = "/api/bots"
RUN_PATH = f"{BOT_PATH}/runs/"
Response = tuple[int, dict[str, Any]]


def local_bot_service(
    path: Path | str, *, runtime: Any, connectors: Any, models: Any, teams: Any = None
) -> BotService:
    """Build the service for a resident server. Nothing runs until start()."""
    store = SQLiteBotStore(path)
    browser = BrowserBridge(store.settings)
    return BotService(
        store,
        RuntimeBotModel(runtime, store.settings, models=models, teams=teams),
        GrantedBotTools(store, connectors, browser=browser),
        IdleInferenceGate(interactive_activity(runtime), store.settings),
        browser=browser,
    )


def is_bot_path(path: str) -> bool:
    return path == BOT_PATH or path.startswith(f"{BOT_PATH}/")


class BotEndpoints:
    """Translate requests into service calls. Every change requires POST."""

    def __init__(self, service: BotService) -> None:
        self.service = service

    def get(self, path: str, query: dict[str, list[str]]) -> Response:
        routes: dict[str, Callable[[dict[str, list[str]]], Response]] = {
            BOT_PATH: self._overview,
            f"{BOT_PATH}/runs": self._runs,
            f"{BOT_PATH}/approvals": self._approvals,
            f"{BOT_PATH}/notes": self._notes,
            f"{BOT_PATH}/messages": self._messages,
            f"{BOT_PATH}/events": self._events,
        }
        if path.startswith(RUN_PATH):
            run_id = path.removeprefix(RUN_PATH)
            return self._respond(
                path, lambda: _ok("bot-run", **self.service.run_detail(run_id))
            )
        route = routes.get(path)
        return self._respond(path, None if route is None else lambda: route(query))

    def post(self, path: str, payload: dict[str, Any]) -> Response:
        routes: dict[str, Callable[[dict[str, Any]], Response]] = {
            BOT_PATH: self._configure,
            f"{BOT_PATH}/delete": self._delete,
            f"{BOT_PATH}/run": self._run,
            f"{BOT_PATH}/cancel": self._cancel,
            f"{BOT_PATH}/pause": self._pause,
            f"{BOT_PATH}/approvals/resolve": self._resolve,
            f"{BOT_PATH}/message": self._send_message,
            f"{BOT_PATH}/messages/clear": self._clear_messages,
            f"{BOT_PATH}/notes": self._save_note,
            f"{BOT_PATH}/notes/delete": self._delete_note,
            f"{BOT_PATH}/settings": self._settings,
            # Listing tools starts connector processes, so it is not a GET.
            f"{BOT_PATH}/tools": self._tools,
            # Collecting an action hands it out, so it is not a GET either.
            f"{BOT_PATH}/browser/next": self._next_browser_action,
            f"{BOT_PATH}/browser/result": self._browser_result,
        }
        route = routes.get(path)
        return self._respond(path, None if route is None else lambda: route(payload))

    @staticmethod
    def _respond(path: str, action: Optional[Callable[[], Response]]) -> Response:
        if action is None:
            return 404, {"error": f"unknown endpoint: {path}"}
        try:
            return action()
        except BotError as exc:
            return exc.status, {"error": str(exc), "code": exc.reason}
        except ValueError as exc:
            return 400, {"error": str(exc), "code": "invalid_request"}

    def _overview(self, _query: dict[str, list[str]]) -> Response:
        return _ok("bots", **self.service.overview())

    def _runs(self, query: dict[str, list[str]]) -> Response:
        runs = self.service.runs(query.get("bot_id", [None])[0], **_integers(query, "limit"))
        return _ok("bot-runs", runs=[run.to_dict() for run in runs])

    def _approvals(self, _query: dict[str, list[str]]) -> Response:
        return _ok(
            "bot-approvals", approvals=[item.to_dict() for item in self.service.approvals()]
        )

    def _notes(self, query: dict[str, list[str]]) -> Response:
        notes = self.service.notes(_query_text(query, "bot_id"))
        return _ok("bot-notes", notes=[note.to_dict() for note in notes])

    def _messages(self, query: dict[str, list[str]]) -> Response:
        messages = self.service.messages(
            _query_text(query, "bot_id"), **_integers(query, "limit")
        )
        return _ok("bot-messages", messages=[message.to_dict() for message in messages])

    def _events(self, query: dict[str, list[str]]) -> Response:
        events, latest = self.service.events(**_integers(query, "after", "limit"))
        return _ok("bot-events", events=[event.to_dict() for event in events], latest=latest)

    def _configure(self, payload: dict[str, Any]) -> Response:
        bot = self.service.configure(payload)
        return _ok(
            "bot",
            200 if payload.get("id") else 201,
            bot=bot.to_dict(),
            warnings=self.service.warnings(bot),
        )

    def _delete(self, payload: dict[str, Any]) -> Response:
        bot_id = _text(payload, "bot_id")
        self.service.delete(bot_id)
        return _ok("bot-deleted", bot_id=bot_id, removed=True)

    def _run(self, payload: dict[str, Any]) -> Response:
        run = self.service.run_now(_text(payload, "bot_id"))
        return _ok("bot-run", 202, run=run.to_dict())

    def _cancel(self, payload: dict[str, Any]) -> Response:
        run_id = _text(payload, "run_id")
        return _ok("bot-cancelled", run_id=run_id, cancelled=self.service.cancel(run_id))

    def _pause(self, payload: dict[str, Any]) -> Response:
        # Required, so an empty request can never resume paused bots.
        paused = payload.get("paused")
        if not isinstance(paused, bool):
            raise ValueError("paused must be true or false")
        self.service.pause_all(paused)
        return _ok("bots-paused", paused=paused)

    def _resolve(self, payload: dict[str, Any]) -> Response:
        approval = self.service.decide(
            _text(payload, "approval_id"),
            _text(payload, "call_hash"),
            _text(payload, "decision"),
        )
        return _ok("bot-approval", approval=approval.to_dict())

    def _send_message(self, payload: dict[str, Any]) -> Response:
        message, run = self.service.send_message(
            _text(payload, "bot_id"), _text(payload, "content")
        )
        return _ok("bot-message", 202, message=message.to_dict(), run=run.to_dict())

    def _clear_messages(self, payload: dict[str, Any]) -> Response:
        self.service.clear_messages(_text(payload, "bot_id"))
        return _ok("bot-messages-cleared", status="success")

    def _save_note(self, payload: dict[str, Any]) -> Response:
        note = self.service.save_note(
            _text(payload, "bot_id"),
            _text(payload, "content"),
            note_id=_text(payload, "note_id") if payload.get("note_id") else None,
        )
        return _ok("bot-note", note=note.to_dict())

    def _delete_note(self, payload: dict[str, Any]) -> Response:
        note_id = _text(payload, "note_id")
        self.service.delete_note(note_id)
        return _ok("bot-note-deleted", note_id=note_id, removed=True)

    def _settings(self, payload: dict[str, Any]) -> Response:
        return _ok("bot-settings", settings=self.service.update_settings(payload).to_dict())

    def _tools(self, _payload: dict[str, Any]) -> Response:
        return _ok("bot-tools", **self.service.available_tools())

    def _next_browser_action(self, payload: dict[str, Any]) -> Response:
        wait = payload.get("wait_seconds", 0)
        if isinstance(wait, bool) or not isinstance(wait, (int, float)) or not wait >= 0:
            raise ValueError("wait_seconds must be a number of at least 0")
        return _ok(
            "bot-browser-action",
            **self._browser().next(
                _text(payload, "client_id"),
                holding=_texts(payload, "holding"),
                held_bots=_texts(payload, "held_bots"),
                wait_seconds=float(wait),
            ),
        )

    def _browser_result(self, payload: dict[str, Any]) -> Response:
        accepted = self._browser().answer(
            _text(payload, "client_id"), _text(payload, "action_id"), payload
        )
        return _ok("bot-browser-result", accepted=accepted)

    def _browser(self) -> BrowserBridge:
        if self.service.browser is None:
            raise BotNotFound("this server has no browser")
        return self.service.browser


def _ok(schema: str, code: int = 200, /, **values: Any) -> Response:
    return code, {"schema": f"machboost.{schema}.v1", **values}


def _integers(query: dict[str, list[str]], *names: str) -> dict[str, int]:
    return {name: int(query[name][0]) for name in names if query.get(name)}


def _query_text(query: dict[str, list[str]], name: str) -> str:
    return _text({name: query.get(name, [""])[0]}, name)


def _text(payload: dict[str, Any], name: str) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing required field: {name}")
    return value.strip()


def _texts(payload: dict[str, Any], name: str) -> list[str]:
    values = payload.get(name) or []
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{name} must be an array of text")
    return values
