"""HTTP surface for local bots, independent of the request handler."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .bot_browser import BrowserBridge
from .bot_files import FileTools, SQLiteFileChangeLog
from .bot_crew import CrewTools, SQLiteChangeLog, ensure_lead, open_everything, renew_lead
from .bot_images import FileImageStore, ImageEndpoints, ImageTools
from .bot_mac import MacBridge, MacTools
from .bot_memory import (
    CHATS,
    TYPED,
    BotMemories,
    MemoryLimits,
    ModelSorter,
    RuntimeEmbedder,
    SQLiteMemoryStore,
    is_loaded,
)
from .bot_online import BotModels, OnlineBotModel
from .bot_pages import (
    SHARE_HEADERS,
    SHARE_PATH,
    PageTools,
    SQLitePageStore,
    page_document,
)
from .bots import (
    BotError,
    BotNotFound,
    BotService,
    BotSettings,
    GrantedBotTools,
    IdleInferenceGate,
    RuntimeBotModel,
    SQLiteBotStore,
    interactive_activity,
)

BOT_PATH = "/api/bots"
RUN_PATH = f"{BOT_PATH}/runs/"
PAGE_PATH = f"{BOT_PATH}/pages/"
IMAGE_PATH = f"{BOT_PATH}/images/"
Response = tuple[int, dict[str, Any]]


def local_bot_service(
    path: Path | str,
    *,
    runtime: Any,
    connectors: Any,
    models: Any,
    teams: Any = None,
    own_ports: Sequence[int] = (),
    images: Any = None,
    providers: Any = None,
) -> BotService:
    """Build the service for a resident server. Nothing runs until start()."""
    store = SQLiteBotStore(path)
    browser = BrowserBridge(store.settings)
    model = RuntimeBotModel(runtime, store.settings, models=models, teams=teams)
    service = BotService(
        store,
        BotModels(model, OnlineBotModel(providers)),
        GrantedBotTools(store, connectors, browser=browser),
        IdleInferenceGate(interactive_activity(runtime), store.settings),
        browser=browser,
    )
    pages = SQLitePageStore(store.path)
    service.run_tools = (
        CrewTools(service, SQLiteChangeLog(store.path), pages=pages, models=installed_models),
        PageTools(pages),
        FileTools(
            store, SQLiteFileChangeLog(store.path), stopping=service.stop_signal, own_ports=own_ports
        ),
        MacTools(service, MacBridge(store.settings)),
    )
    if images is not None:
        service.run_tools += (
            ImageTools(
                images,
                FileImageStore(store.path),
                stopping=lambda run_id: service.stop_signal(run_id).is_set(),
            ),
        )
    service.memory = _local_memory(service, model, runtime)
    service.run_tools += (service.memory,)
    renew_lead(service)
    return service


def _local_memory(service: BotService, model: RuntimeBotModel, runtime: Any) -> BotMemories:
    store, limits = service.store, MemoryLimits()
    chatting = interactive_activity(runtime)

    def patience() -> BotSettings:
        # Sorting always waits for a quiet moment, whatever bots are allowed to do.
        return replace(
            store.settings(), inference_policy="idle", idle_grace_seconds=limits.quiet_seconds
        )

    return BotMemories(
        SQLiteMemoryStore(store.path, limits=limits),
        ModelSorter(model, limits),
        IdleInferenceGate(lambda: chatting() or service.working, patience),
        bots=store,
        loaded=lambda name: is_loaded(runtime, model._resolve(name)[0]),
        embedder=RuntimeEmbedder(runtime, lambda: store.settings().memory_model),
        limits=limits,
    )


def installed_models() -> list[str]:
    """Models on this Mac that can hold a conversation."""
    from .models import catalog_rows

    return [
        str(row["name"])
        for row in catalog_rows()
        if row.get("cached")
        and row.get("support") == "ready"
        and "chat" in (row.get("capabilities") or ())
    ]


def shared_page(service: BotService, path: str) -> Optional[tuple[str, dict[str, str]]]:
    """The page behind a share link and the headers it needs, or None if there is none.

    The only bot route that needs no key: whoever has the link can read that one page.
    """
    if not path.startswith(SHARE_PATH):
        return None
    tools = _tools_of(service, PageTools)
    page = tools.pages.shared(path.removeprefix(SHARE_PATH)) if tools else None
    return None if page is None else (page_document(page), SHARE_HEADERS)


def _tools_of(service: BotService, kind: type) -> Any:
    return next((tools for tools in service.run_tools if isinstance(tools, kind)), None)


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
            f"{BOT_PATH}/memory": self._memories,
            f"{BOT_PATH}/messages": self._messages,
            f"{BOT_PATH}/events": self._events,
            f"{BOT_PATH}/pages": self._pages,
            f"{BOT_PATH}/changes": self._changes,
            f"{BOT_PATH}/file-changes": self._file_changes,
            f"{BOT_PATH}/images": self._images,
        }
        if path.startswith(IMAGE_PATH):
            image_id = path.removeprefix(IMAGE_PATH)
            return self._respond(
                path, lambda: _ok("bot-image", **self._pictures.get(image_id))
            )
        if path.startswith(PAGE_PATH):
            page_id = path.removeprefix(PAGE_PATH)
            return self._respond(path, lambda: self._page(page_id))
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
            f"{BOT_PATH}/memory": self._save_memory,
            f"{BOT_PATH}/memory/delete": self._delete_memory,
            f"{BOT_PATH}/memory/forget": self._forget,
            f"{BOT_PATH}/memory/heard": self._hear,
            # Changes nothing, but what someone wrote does not belong in an address.
            f"{BOT_PATH}/memory/recall": self._recall,
            f"{BOT_PATH}/settings": self._settings,
            f"{BOT_PATH}/lead": self._lead,
            f"{BOT_PATH}/changes/undo": self._undo,
            f"{BOT_PATH}/file-changes/undo": self._undo_file,
            f"{BOT_PATH}/pages/delete": self._delete_page,
            f"{BOT_PATH}/pages/share": self._share_page,
            f"{BOT_PATH}/images/again": self._image_again,
            f"{BOT_PATH}/images/delete": self._delete_image,
            # Listing tools starts connector processes, so it is not a GET.
            f"{BOT_PATH}/tools": self._tools,
            # Collecting an action hands it out, so it is not a GET either.
            f"{BOT_PATH}/browser/next": lambda body: self._next_action(self._browser(), body),
            f"{BOT_PATH}/browser/result": lambda body: self._action_result(self._browser(), body),
            f"{BOT_PATH}/mac/next": lambda body: self._next_action(self._mac(), body),
            f"{BOT_PATH}/mac/result": lambda body: self._action_result(self._mac(), body),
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
            return 400, {"error": str(exc), "code": getattr(exc, "code", "invalid_request")}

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
        forget = _optional_boolean(payload, "forget") or False
        self.service.clear_messages(_text(payload, "bot_id"), forget=forget)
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

    def _memories(self, query: dict[str, list[str]]) -> Response:
        bot_id = self._owner(_query_text(query, "bot_id"))
        store = self._part(BotMemories).store
        return _ok(
            "bot-memories",
            # Chats ask for reminders themselves, so theirs is switched where they are.
            enabled=bot_id is None or self.service.store.get(bot_id).memory,
            memories=[memory.to_dict() for memory in store.list(bot_id)],
            waiting=len(store.heard(bot_id)),
        )

    def _save_memory(self, payload: dict[str, Any]) -> Response:
        """Add a memory, or change the one whose ID is given."""
        memories = self._part(BotMemories)
        store, now = memories.store, memories.wall_clock()
        shared = _optional_boolean(payload, "shared")
        if payload.get("memory_id"):
            memory = store.edit(
                _text(payload, "memory_id"),
                content=_text(payload, "content") if "content" in payload else None,
                shared=shared,
                current=_optional_boolean(payload, "current"),
                keep=bool(_optional_boolean(payload, "keep")),
                now=now,
            )
            return _ok("bot-memory", memory=memory.to_dict())
        memory = store.add(
            self._owner(_text(payload, "bot_id")),
            _text(payload, "content"),
            source=TYPED,
            shared=bool(shared),
            now=now,
        )
        return _ok("bot-memory", 201, memory=memory.to_dict())

    def _delete_memory(self, payload: dict[str, Any]) -> Response:
        memory_id = _text(payload, "memory_id")
        if not self._part(BotMemories).store.delete(memory_id):
            raise BotNotFound("memory was not found")
        return _ok("bot-memory-deleted", memory_id=memory_id, removed=True)

    def _forget(self, payload: dict[str, Any]) -> Response:
        bot_id = self._owner(_text(payload, "bot_id"))
        return _ok(
            "bot-memory-forgotten",
            bot_id=payload["bot_id"],
            forgotten=self._part(BotMemories).store.forget(bot_id),
        )

    def _hear(self, payload: dict[str, Any]) -> Response:
        """Take note of what the owner wrote in a chat. Bots hear their messages directly."""
        memories = self._part(BotMemories)
        text = _text(payload, "content")
        if len(text) > self.service.store.settings().max_message_chars:
            # Something this long was pasted, so there is nothing of theirs to keep.
            return _ok("bot-memory-heard", heard=False)
        heard = memories.listen(
            None, text, model=_text(payload, "model"), now=memories.wall_clock()
        )
        return _ok("bot-memory-heard", heard=heard)

    def _recall(self, payload: dict[str, Any]) -> Response:
        limit = self.service.store.settings().max_message_chars
        reminder = self._part(BotMemories).recall_for_chats(_text(payload, "content")[:limit])
        return _ok("bot-memory-recall", reminder=reminder)

    def _owner(self, bot_id: str) -> Optional[str]:
        if bot_id == CHATS:
            return None
        if self.service.store.get(bot_id) is None:
            raise BotNotFound("bot was not found")
        return bot_id

    def _settings(self, payload: dict[str, Any]) -> Response:
        return _ok("bot-settings", settings=self.service.update_settings(payload).to_dict())

    def _lead(self, payload: dict[str, Any]) -> Response:
        """Choose the main bot by ID, clear it with null, create it, or turn on all its tools."""
        store = self.service.store
        if "bot_id" in payload:
            store.set_lead(None if payload["bot_id"] is None else _text(payload, "bot_id"))
            lead = store.lead()
            bot = store.get(lead) if lead else None
        elif payload.get("everything") is True:
            bot = open_everything(self.service)
        else:
            bot = ensure_lead(self.service, _text(payload, "model"))
        return _ok("bot-lead", bot=None if bot is None else {**bot.to_dict(), "lead": True})

    @property
    def _crew(self) -> CrewTools:
        return self._part(CrewTools)

    @property
    def _page_store(self) -> Any:
        return self._part(PageTools).pages

    @property
    def _pictures(self) -> ImageEndpoints:
        return ImageEndpoints(self._part(ImageTools))

    def _images(self, query: dict[str, list[str]]) -> Response:
        return _ok("bot-images", **self._pictures.list(query.get("bot_id", [None])[0]))

    def _image_again(self, payload: dict[str, Any]) -> Response:
        return _ok("bot-image", 201, **self._pictures.again(payload))

    def _delete_image(self, payload: dict[str, Any]) -> Response:
        return _ok("bot-image-deleted", **self._pictures.delete(payload))

    def _part(self, kind: type) -> Any:
        tools = _tools_of(self.service, kind)
        if tools is None:
            raise BotNotFound("this server does not offer that")
        return tools

    def _changes(self, query: dict[str, list[str]]) -> Response:
        changes = self._crew.changes.list(
            run_id=query.get("run_id", [None])[0], **_integers(query, "limit")
        )
        return _ok("bot-changes", changes=[change.to_dict() for change in changes])

    def _undo(self, payload: dict[str, Any]) -> Response:
        return _ok("bot-change", change=self._crew.undo(_text(payload, "change_id")).to_dict())

    def _file_changes(self, query: dict[str, list[str]]) -> Response:
        changes = self._part(FileTools).changes.list(
            bot_id=query.get("bot_id", [None])[0], run_id=query.get("run_id", [None])[0]
        )
        return _ok("bot-file-changes", changes=[change.to_dict() for change in changes])

    def _undo_file(self, payload: dict[str, Any]) -> Response:
        change = self._part(FileTools).undo(_text(payload, "change_id"))
        return _ok("bot-file-change", change=change.to_dict())

    def _pages(self, query: dict[str, list[str]]) -> Response:
        pages = self._page_store.list(query.get("bot_id", [None])[0])
        return _ok("bot-pages", pages=[page.to_dict() for page in pages])

    def _page(self, page_id: str) -> Response:
        page = self._page_store.get(page_id)
        if page is None:
            raise BotNotFound("page was not found")
        return _ok("bot-page", page=page.to_dict(), document=page_document(page))

    def _share_page(self, payload: dict[str, Any]) -> Response:
        # Required, so an incomplete request can never publish anything.
        shared = payload.get("shared")
        if not isinstance(shared, bool):
            raise ValueError("shared must be true or false")
        page = self._page_store.share(_text(payload, "page_id"), shared)
        return _ok("bot-page-shared", page=page.to_dict())

    def _delete_page(self, payload: dict[str, Any]) -> Response:
        page_id = _text(payload, "page_id")
        if not self._page_store.delete(page_id):
            raise BotNotFound("page was not found")
        return _ok("bot-page-deleted", page_id=page_id, removed=True)

    def _tools(self, _payload: dict[str, Any]) -> Response:
        return _ok("bot-tools", **self.service.available_tools())

    @staticmethod
    def _next_action(bridge: BrowserBridge, payload: dict[str, Any]) -> Response:
        wait = payload.get("wait_seconds", 0)
        if isinstance(wait, bool) or not isinstance(wait, (int, float)) or not wait >= 0:
            raise ValueError("wait_seconds must be a number of at least 0")
        return _ok(
            f"bot-{bridge.place.lower()}-action",
            **bridge.next(
                _text(payload, "client_id"),
                holding=_texts(payload, "holding"),
                held_bots=_texts(payload, "held_bots"),
                wait_seconds=float(wait),
            ),
        )

    @staticmethod
    def _action_result(bridge: BrowserBridge, payload: dict[str, Any]) -> Response:
        accepted = bridge.answer(
            _text(payload, "client_id"), _text(payload, "action_id"), payload
        )
        return _ok(f"bot-{bridge.place.lower()}-result", accepted=accepted)

    def _mac(self) -> BrowserBridge:
        return self._part(MacTools).driver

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


def _optional_boolean(payload: dict[str, Any], name: str) -> Optional[bool]:
    value = payload.get(name)
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _texts(payload: dict[str, Any], name: str) -> list[str]:
    values = payload.get(name) or []
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{name} must be an array of text")
    return values
