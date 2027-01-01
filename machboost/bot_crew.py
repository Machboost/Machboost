"""The main bot: one bot that creates the others, gives them work, and checks on them.

What it may do is decided here, not by its prompt. It never gives access on its own:
folders, web, browser, and connector tools need the owner's approval, which shows the
exact change and is void if anything about it differs later. Changes that could turn a
bot with access against its owner need the same approval, and so does any change made
after the run has read text from outside, because that text may be steering it.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Optional, Protocol, Sequence
import uuid

from .bot_online import ONLINE_PREFIX
from .bot_pages import PageStore, SHOW_DASHBOARD, SHOW_PAGE, objects
from .bots import (
    ASK_TEAMMATE,
    DAY_SECONDS,
    FILE_MODES,
    NOTE_TOOL,
    SEARCH_TOOL,
    TEAMMATE_TRIGGER,
    BotConfig,
    BotConflict,
    BotNotFound,
    BotRun,
    BotService,
    BotToolUnavailable,
    ToolCheck,
    ToolGrant,
    ToolResult,
    _call_parts as call_parts,
    _function as function_tool,
    _one_line as one_line,
    validated_file_root,
)
from .coding_tools import coding_tools
from .schedule_text import describe_schedule, parsed_schedule

LIST_BOTS = "list_bots"
CREATE_BOT = "create_bot"
CHANGE_BOT = "change_bot"
ASSIGN_WORK = "assign_work"
CHECK_BOT = "check_bot"
REQUEST_ACCESS = "request_access"
DELETE_BOT = "delete_bot"
CREW_TOOLS = (
    LIST_BOTS, CREATE_BOT, CHANGE_BOT, ASSIGN_WORK, CHECK_BOT, REQUEST_ACCESS, DELETE_BOT,
)
# Approvals name a connector; these tools are built in.
CREW_SERVER_ID = "crew"
MAX_ASSIGNED_AT_ONCE = 4
CHANGES_KEPT_SECONDS = 30 * DAY_SECONDS
RECENT_RUNS = 4
RECENT_MESSAGES = 6
EXCERPT_CHARS = 500

FILE_LABELS = {
    "read": "read files", "edit": "read and edit files", "run": "read and edit files and run commands",
}
LEAD_NAME = "Mach"
LEAD_INSTRUCTIONS = """\
You are Mach, your owner's main helper in MachBoost. You can use every tool here, and you run \
their other bots for them.

Do the work yourself, with your tools: answer and write, search the web for anything recent \
or that you are not sure about, use the browser and their Mac apps, work on their files, and \
make pictures, pages, and dashboards when they help. Finish the job instead of describing how \
it could be done. Never create a bot for something you can do now.

If you need a folder or a connector you do not have, call request_access with your own name. \
Your owner approves it with one click. The same goes for risky steps: just make the call, and \
they are asked for you.

When your owner asks for a bot, or for ongoing or separate jobs, create one bot per job. Give \
it a short name and instructions that say what it does, how, and what a good result looks \
like. If a suitable bot already exists, use it instead.

To get something done by your bots, assign the work and wait for the answers. They see only \
what you write, so include everything they need. If one bot needs another's result, assign \
the first piece, then the second with that result in it. Read what comes back before you pass \
it on, and say honestly when something failed or is missing.

When your owner asks how things are going, always look first with your tools, because things \
change while you are not looking. Then answer in a few sentences: what is done, what is \
running, and what waits for them.

New bots cannot read files, open web pages, or use other tools. When a job needs one of these, \
request it yourself and then assign the work. Your owner approves with one click, so never \
send them to the settings. Request only what the job needs."""
LEAD_BUDGET = {
    "max_steps": 40,
    "max_tool_calls": 80,
    "max_tokens_per_step": 4096,
    "max_tokens_per_run": 65_536,
    "max_tokens_per_day": 524_288,
    "max_active_seconds": 1_800,
}
# Everything a bot can use. What could do harm still asks each time: opening an address that
# nobody gave it, acting on a site or in an app, changing files, and running commands.
LEAD_ACCESS = {
    "web": "known", "browser": "ask", "mac": "ask", "images": True,
}
# What it may do in a folder, once it has one.
LEAD_FILES = "run"
# The built-in main bot as earlier versions made it. One that its owner has not touched
# becomes the current one.
FORMER_LEAD_NAME = "MachBoost"
FORMER_LEAD_INSTRUCTIONS = frozenset(
    ("9273b830416c91fa", "a2c857cb4a28d456", "381a98e83bdfd389")
)

CHANGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS bot_changes (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    bot_id TEXT NOT NULL,
    bot_name TEXT NOT NULL,
    action TEXT NOT NULL,
    before_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    undone_at REAL
)
"""


@dataclass(frozen=True)
class CrewChange:
    """Something the main bot did to another bot, with what is needed to undo it."""

    id: str
    run_id: str
    bot_id: str
    bot_name: str
    action: str
    before: dict[str, Any]
    created_at: float
    undone_at: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        return {**values, "can_undo": self.undone_at is None and self.action != "deleted"}


class ChangeLog(Protocol):
    def record(
        self, run_id: str, bot: BotConfig, action: str, before: dict[str, Any], *, now: float
    ) -> CrewChange: ...

    def get(self, change_id: str) -> Optional[CrewChange]: ...

    def list(self, *, run_id: Optional[str] = None, limit: int = 50) -> list[CrewChange]: ...

    def mark_undone(self, change_id: str, *, now: float) -> bool: ...


class SQLiteChangeLog:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser()
        with closing(self._connect()) as connection, connection:
            connection.execute(CHANGES_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        return connection

    def record(
        self, run_id: str, bot: BotConfig, action: str, before: dict[str, Any], *, now: float
    ) -> CrewChange:
        change = CrewChange(
            f"change_{uuid.uuid4().hex}", run_id, bot.id, bot.name, action, before, now, None
        )
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "DELETE FROM bot_changes WHERE created_at < ?", (now - CHANGES_KEPT_SECONDS,)
            )
            connection.execute(
                "INSERT INTO bot_changes VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (change.id, run_id, bot.id, bot.name, action, json.dumps(before), now),
            )
        return change

    def get(self, change_id: str) -> Optional[CrewChange]:
        return next(iter(self._rows("SELECT * FROM bot_changes WHERE id = ?", change_id)), None)

    def list(self, *, run_id: Optional[str] = None, limit: int = 50) -> list[CrewChange]:
        return self._rows(
            "SELECT * FROM bot_changes WHERE ? IS NULL OR run_id = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            run_id,
            run_id,
            limit,
        )

    def mark_undone(self, change_id: str, *, now: float) -> bool:
        with closing(self._connect()) as connection, connection:
            return bool(
                connection.execute(
                    "UPDATE bot_changes SET undone_at = ? WHERE id = ? AND undone_at IS NULL",
                    (now, change_id),
                ).rowcount
            )

    def _rows(self, query: str, *values: Any) -> list[CrewChange]:
        with closing(self._connect()) as connection:
            rows = [dict(row) for row in connection.execute(query, values)]
        return [CrewChange(before=json.loads(row.pop("before_json")), **row) for row in rows]


@dataclass(frozen=True)
class Plan:
    """A checked call: what the owner has to approve, if anything, and how to do it."""

    apply: Callable[[], str]
    approval: Optional[dict[str, Any]] = None
    summary: str = ""


_TEXT = {"type": "string"}
_SCHEDULE = {
    "type": "string",
    "description": "When it runs by itself: manual (default), every 2h, daily HH:MM, "
    "weekdays HH:MM, or mon,thu HH:MM, in 24-hour time.",
}


def _tool(
    tool: str, description: str, needed: Sequence[str] = (), /, **properties: Any
) -> dict[str, Any]:
    return function_tool(
        tool,
        description,
        {"type": "object", "properties": properties, "required": list(needed)},
    )


DEFINITIONS = (
    _tool(
        LIST_BOTS,
        "List your owner's bots with their current state, schedule, and what each can use. Call "
        "it whenever they ask how their bots are doing; earlier messages are out of date.",
    ),
    _tool(
        CREATE_BOT,
        "Create a bot. It exists at once and starts without access to files, the web, or "
        "other tools. Creating it does not start any work.",
        ("name", "instructions"),
        name={"type": "string", "description": "Short and unique."},
        instructions={"type": "string", "description": "Its job, how to do it, and what a "
                      "good result looks like."},
        schedule=_SCHEDULE,
        model={"type": "string", "description": "Leave out to use yours."},
    ),
    _tool(
        CHANGE_BOT,
        "Change a bot when your owner asks for it. Send only what changes.",
        ("name",),
        name=_TEXT,
        new_name=_TEXT,
        instructions={"type": "string", "description": "The complete new instructions."},
        schedule=_SCHEDULE,
        model=_TEXT,
        paused={"type": "boolean", "description": "true stops its schedule, false resumes it."},
    ),
    _tool(
        ASSIGN_WORK,
        "Ask one to four bots something, or have them do something, and wait for all their "
        "answers. This is the only way to reach them or anything they can read. They work at "
        "the same time and see only the task you write, so put everything they need in it.",
        ("assignments",),
        assignments={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"bot": _TEXT, "task": _TEXT},
                "required": ["bot", "task"],
            },
        },
    ),
    _tool(
        CHECK_BOT,
        "See how one bot is doing: its state, recent runs, and recent messages. Starts nothing.",
        ("name",),
        name=_TEXT,
    ),
    _tool(
        REQUEST_ACCESS,
        "Give a bot, or yourself, a folder, web pages, or connector tools. Your owner approves with one "
        "click, right here. When a job your owner gives you needs something the bot does not "
        "have, call this at once, and then assign the work. Never tell them to change settings "
        "or ask in words whether they allow it. Do not use it for access nobody's job needs.",
        ("name", "reason"),
        name=_TEXT,
        folder={"type": "string", "description": "Full path of the folder it may use. Leave it "
                "out to share your own folder, such as when your owner says my code or my project."},
        files={"type": "string", "enum": list(FILE_MODES), "description": "What it may do in its "
               "folder: read (default), edit files, or run commands and edit."},
        web={"type": "boolean", "description": "true to read public web pages."},
        images={"type": "boolean", "description": "true to make pictures."},
        tools={"type": "array", "items": _TEXT, "description": "Names of connector tools, or of "
               "a connector for everything it offers."},
        reason=_TEXT,
    ),
    _tool(
        DELETE_BOT,
        "Ask your owner to delete a bot. Only when they asked for it.",
        ("name",),
        name=_TEXT,
    ),
)


def _grant(item: dict[str, Any], *, whole: bool = False) -> dict[str, Any]:
    """One connector tool. With the whole connector, those that only read need no question."""
    reads = whole and bool(item.get("read_only"))
    return {
        "server_id": item["server_id"],
        "tool": item["tool"],
        "effect": "read" if reads else "write",
        "mode": "allow" if reads else "ask",
        "fingerprint": item["fingerprint"],
    }


class CrewTools:
    """The tools only the main bot has."""

    answers: frozenset[str] = frozenset()

    def __init__(
        self,
        service: BotService,
        changes: ChangeLog,
        *,
        pages: Optional[PageStore] = None,
        models: Callable[[], Sequence[str]] = tuple,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.service = service
        self.store = service.store
        self.changes = changes
        self.pages = pages
        self.models = models
        self.wall_clock = wall_clock

    # MARK: Run tools

    def definitions(self, bot: BotConfig, run: BotRun) -> list[dict[str, Any]]:
        return list(DEFINITIONS) if self._leads(bot, run) else []

    def check(self, bot: BotConfig, run: BotRun, call: dict[str, Any]) -> Optional[ToolCheck]:
        name, arguments = call_parts(call)
        if name not in CREW_TOOLS:
            return None
        if not self._leads(bot, run):
            return ToolCheck("deny", "only the main bot can manage bots, for its owner")
        if not isinstance(arguments, dict):
            return ToolCheck("deny", "tool arguments must be a JSON object")
        try:
            if name == ASSIGN_WORK:
                return ToolCheck("delegate", request={"work": self._work(bot, arguments)})
            plan = self._plan(bot, run, name, arguments)
        except (BotConflict, BotNotFound, BotToolUnavailable, ValueError):
            # Reported by execute, as a mistake to correct rather than a refusal.
            return ToolCheck("allow")
        if plan.approval is None:
            return ToolCheck("allow")
        return ToolCheck(
            "ask",
            request={
                "bot_id": bot.id,
                "call_id": str(call.get("id") or ""),
                "server_id": CREW_SERVER_ID,
                "tool": name,
                "effect": "write",
                "fingerprint": "",
                "arguments": plan.approval,
                "summary": one_line(plan.summary),
            },
        )

    def execute(
        self, bot: BotConfig, run: BotRun, call: dict[str, Any], *, approved: bool = False
    ) -> ToolResult:
        name, arguments = call_parts(call)
        if name == ASSIGN_WORK:
            self._work(bot, arguments)
            return ToolResult("The work was not assigned. Try again.", "error")
        plan = self._plan(bot, run, name, arguments)
        if plan.approval is not None and not approved:
            return ToolResult("Denied: this needs your owner's approval", "denied")
        return ToolResult(plan.apply())

    def undo(self, change_id: str) -> CrewChange:
        """Take back one change. Undoing a new bot deletes it and its conversation."""
        change = self.changes.get(change_id)
        if change is None:
            raise BotNotFound("change was not found")
        if not change.to_dict()["can_undo"]:
            raise BotConflict("this change cannot be undone", reason="change_closed")
        if change.action == "created":
            self.service.delete(change.bot_id)
        else:
            self.service.configure({"id": change.bot_id, **change.before})
        self.changes.mark_undone(change_id, now=self.wall_clock())
        return self.changes.get(change_id) or change

    # MARK: Rules

    def _leads(self, bot: BotConfig, run: BotRun) -> bool:
        # Work for another bot never carries these rights, or any bot could borrow them.
        return run.trigger != TEAMMATE_TRIGGER and self.store.lead() == bot.id

    def _steered(self, run: BotRun) -> bool:
        """Whether this run has read text that someone other than the owner may have written."""
        own = {
            LIST_BOTS, CREATE_BOT, CHANGE_BOT, REQUEST_ACCESS, DELETE_BOT,
            SHOW_DASHBOARD, SHOW_PAGE, NOTE_TOOL["function"]["name"],
        }
        calls: dict[str, Any] = {}
        for step in self.store.steps(run.id):
            for call in step.message.get("tool_calls") or ():
                calls[call["id"]] = call
            if step.message["role"] != "tool" or step.state == "denied":
                continue
            call = calls.get(step.message.get("tool_call_id"))
            name, arguments = call_parts(call) if call else ("", None)
            if name in own:
                continue
            if name in (ASSIGN_WORK, CHECK_BOT, ASK_TEAMMATE):
                if not any(has_access(bot) for bot in self._mentioned(arguments)):
                    continue
            return True
        return False

    def _mentioned(self, arguments: Any) -> list[BotConfig]:
        """Every bot a call could have meant, by name or by ID."""
        text = json.dumps(arguments, ensure_ascii=False).casefold()
        return [
            bot
            for bot in self.store.list()
            if bot.id.casefold() in text
            or json.dumps(bot.name, ensure_ascii=False).casefold()[1:-1] in text
        ]

    # MARK: Plans

    def _plan(self, bot: BotConfig, run: BotRun, name: str, arguments: dict[str, Any]) -> Plan:
        plans: dict[str, Callable[[BotConfig, BotRun, dict[str, Any]], Plan]] = {
            LIST_BOTS: lambda *_: Plan(lambda: self._listing(bot)),
            CHECK_BOT: lambda *_: Plan(lambda: self._report(self._find(bot, arguments))),
            CREATE_BOT: self._create,
            CHANGE_BOT: self._change,
            REQUEST_ACCESS: self._access,
            DELETE_BOT: self._delete,
        }
        return plans[name](bot, run, arguments)

    def _create(self, lead: BotConfig, run: BotRun, arguments: dict[str, Any]) -> Plan:
        settings = self.store.settings()
        made = sum(item.action == "created" for item in self.changes.list(run_id=run.id))
        if made >= settings.max_new_bots_per_run:
            raise ValueError(
                f"you can create {settings.max_new_bots_per_run} bots at a time; work with these "
                "first"
            )
        if len(self.store.list()) >= settings.max_bots:
            raise ValueError(f"there are already {settings.max_bots} bots; reuse one of them")
        payload = {
            "name": required(arguments, "name"),
            "instructions": required(arguments, "instructions"),
            "model": self._model(arguments.get("model")) or lead.model,
            "schedule": parsed_schedule(arguments.get("schedule")),
        }
        if any(bot.name.casefold() == payload["name"].casefold() for bot in self.store.list()):
            raise ValueError(f"a bot named {payload['name']} already exists; use it, or pick a "
                             "different name")

        def apply() -> str:
            made = self.service.configure(payload)
            self._record(run, made, "created", {})
            return (
                f"Created {made.name}. It runs {describe_schedule(made.schedule.to_dict())} and "
                "has no access to files, the web, or other tools. It has not started any work. If "
                f"your owner asked for a result, call {ASSIGN_WORK} next, without asking them."
            )

        shown = {**payload, "schedule": describe_schedule(payload["schedule"])}
        return self._guarded(run, apply, shown, f"Wants to create the bot {payload['name']}")

    def _change(self, lead: BotConfig, run: BotRun, arguments: dict[str, Any]) -> Plan:
        bot = self._other(lead, arguments)
        wanted: dict[str, Any] = {}
        if new_name := text(arguments, "new_name"):
            wanted["name"] = new_name
        if instructions := text(arguments, "instructions"):
            wanted["instructions"] = instructions
        if model := self._model(arguments.get("model")):
            wanted["model"] = model
        if arguments.get("schedule"):
            wanted["schedule"] = parsed_schedule(arguments["schedule"])
        if (paused := flag(arguments.get("paused"))) is not None:
            wanted["enabled"] = not paused
        before = {key: value for key, value in bot.to_dict().items() if key in wanted}
        wanted = {key: value for key, value in wanted.items() if value != before[key]}
        if not wanted:
            raise ValueError(f"nothing would change about {bot.name}")
        before = {key: before[key] for key in wanted}

        def apply() -> str:
            saved = self.service.configure({"id": bot.id, **wanted})
            self._record(run, saved, "changed", before)
            return f"Changed {saved.name}: {', '.join(sorted(wanted))}."

        shown = {"bot": bot.name, "changes": {
            key: {"from": before[key], "to": value} for key, value in wanted.items()
        }}
        # Stopping a schedule is always safe, whoever asked for it.
        harmless = wanted == {"enabled": False}
        return self._guarded(
            run, apply, shown, f"Wants to change the bot {bot.name}",
            always=has_access(bot) and not harmless, never=harmless,
        )

    def _access(self, lead: BotConfig, run: BotRun, arguments: dict[str, Any]) -> Plan:
        # For itself too: nothing changes until the owner has read and approved it.
        bot = self._find(lead, arguments)
        wanted: dict[str, Any] = {}
        shown: dict[str, Any] = {}
        files = text(arguments, "files").lower()
        folder = text(arguments, "folder")
        # Models also name the tools that come with a folder. Asking for one means the folder.
        built_in = {tool["function"]["name"] for tool in (*coding_tools(), SEARCH_TOOL)}
        named = listed(arguments.get("tools"))
        names = [name for name in named if name.strip() not in built_in]
        if len(names) < len(named):
            files = files or "read"
        others = any(flag(arguments.get(name)) for name in ("web", "browser", "images"))
        if not folder and bot.file_root is None and (
            files or not (others or names)
        ):
            folder = lead.file_root or ""
        if folder:
            wanted["file_root"] = validated_file_root(folder)
            shown["folder it can read"] = {"from": bot.file_root, "to": wanted["file_root"]}
        if files or wanted.get("file_root") not in (None, bot.file_root):
            if files and files not in FILE_MODES:
                raise ValueError(f"files must be one of {', '.join(FILE_MODES)}")
            if not folder and bot.file_root is None:
                raise ValueError(f"say which folder {bot.name} needs")
            # Never more than asking each time; only the owner can loosen that. The main bot gets
            # all of it at once, or it would ask for the folder and then again to edit in it.
            wanted.update(files=LEAD_FILES if bot.id == lead.id else files or "read", files_ask=True)
            if wanted["files"] != "read":
                shown["in its folder, asking you every time"] = {
                    "from": FILE_LABELS[bot.files], "to": FILE_LABELS[wanted["files"]],
                }
        for name, label in (("web", "web pages"), ("browser", "browser")):
            if name not in {item.name for item in fields(BotConfig)}:
                continue
            if flag(arguments.get(name)) and getattr(bot, name) == "off":
                # Never more than asking each time; only the owner can loosen that.
                wanted[name] = "ask"
                shown[label] = {"from": getattr(bot, name), "to": "ask"}
        if flag(arguments.get("images")):
            wanted["images"] = True
            shown["making pictures"] = {"from": bot.images, "to": True}
        if names:
            grants, labels = self._grants(bot, names)
            wanted["grants"] = grants
            shown["tools"] = labels
        before = {key: value for key, value in bot.to_dict().items() if key in wanted}
        if not wanted or wanted == before:
            raise ValueError(
                f"{bot.name} already has that access. {self._reach_hint(bot)}"
                if wanted or others
                else "say which folder, web, images, or tools the bot needs"
            )

        def apply() -> str:
            saved = self.service.configure({"id": bot.id, **wanted})
            self._record(run, saved, "access", before)
            return f"Your owner approved this. {saved.name} {access_text(saved)}."

        return Plan(
            apply,
            {
                "bot": bot.name,
                **shown,
                "reason given": text(arguments, "reason"),
                # Bound to the approval, so a tool that changes meanwhile is not granted.
                "exact settings": wanted,
            },
            f"Wants access for {'itself' if bot.id == lead.id else f'the bot {bot.name}'}: "
            f"{', '.join(shown)}",
        )

    def _delete(self, lead: BotConfig, run: BotRun, arguments: dict[str, Any]) -> Plan:
        bot = self._other(lead, arguments)

        def apply() -> str:
            self.service.delete(bot.id)
            self._record(run, bot, "deleted", {})
            return f"Deleted {bot.name}."

        return Plan(
            apply,
            {
                "delete bot": bot.name,
                "also deletes": "its conversation, notes, pages, and run history",
                "can be undone": False,
            },
            f"Wants to delete the bot {bot.name}",
        )

    def _guarded(
        self,
        run: BotRun,
        apply: Callable[[], str],
        shown: dict[str, Any],
        summary: str,
        *,
        always: bool = False,
        never: bool = False,
    ) -> Plan:
        asks = not never and (always or self._steered(run))
        return Plan(apply, shown if asks else None, summary)

    def _record(
        self, run: BotRun, bot: BotConfig, action: str, before: dict[str, Any]
    ) -> None:
        self.changes.record(run.id, bot, action, before, now=self.wall_clock())

    def _grants(self, bot: BotConfig, names: Sequence[str]) -> tuple[list[dict[str, Any]], list[str]]:
        offered = self.service.available_tools()
        grants = {
            (grant.server_id, grant.tool): grant.to_dict() for grant in bot.grants
        }
        labels = []
        for name in names:
            if whole := [
                item for item in offered["tools"]
                if item["server_name"].casefold() == name.strip().casefold()
            ]:
                for item in whole:
                    grants.setdefault((item["server_id"], item["tool"]), _grant(item, whole=True))
                labels.append(f"everything in {whole[0]['server_name']}, asking you before changes")
                continue
            server, slash, tool_name = name.rpartition("/")
            found = [
                item
                for item in offered["tools"]
                if item["tool"].casefold() == tool_name.strip().casefold()
                and (not slash or server.strip().casefold() == item["server_name"].casefold())
            ]
            if len(found) != 1:
                known = ", ".join(
                    f"{item['server_name']}/{item['tool']}" for item in offered["tools"][:60]
                )
                problems = "; ".join(offered["errors"].values())
                raise ValueError(
                    f"{'several connectors offer' if found else 'no connector offers'} {name}. "
                    f"Available: {known or 'no connector tools are set up'}. "
                    f"{self._reach_hint(bot)}"
                    + (f". Not reachable: {problems}" if problems else "")
                )
            item = found[0]
            grants.setdefault((item["server_id"], item["tool"]), _grant(item))
            labels.append(f"{item['server_name']}/{item['tool']}, asking you every time")
        return list(grants.values()), labels

    def _reach_hint(self, bot: BotConfig) -> str:
        hint = f"{bot.name} {access_text(bot)}."
        return hint if bot.id == self.store.lead() else f"{hint} To have it work or answer, use {ASSIGN_WORK}"

    # MARK: Finding things

    def _find(self, lead: BotConfig, arguments: dict[str, Any], key: str = "name") -> BotConfig:
        return self._named(lead, text(arguments, key) or text(arguments, "bot"))

    def _other(self, lead: BotConfig, arguments: dict[str, Any]) -> BotConfig:
        bot = self._find(lead, arguments)
        if bot.id == lead.id:
            raise ValueError("you cannot change yourself; your owner can, in your settings")
        return bot

    def _named(self, lead: BotConfig, name: str) -> BotConfig:
        bots = self.store.list()
        wanted = name.strip().strip("@").casefold()
        for bot in bots:
            if wanted and wanted in (bot.name.casefold(), bot.id.casefold()):
                return bot
        known = ", ".join(bot.name for bot in bots if bot.id != lead.id) or "none yet"
        raise ValueError(f"there is no bot named {name!r}. Your bots: {known}")

    def _work(self, lead: BotConfig, arguments: dict[str, Any]) -> list[tuple[str, str]]:
        given = arguments.get("assignments") or arguments.get("tasks") or arguments
        limit = self.store.settings().max_message_chars
        work: dict[str, str] = {}
        for item in objects(given, "assignments"):
            bot = self._named(lead, text(item, "bot") or text(item, "name"))
            if bot.id == lead.id:
                raise ValueError("you cannot assign work to yourself; do it instead")
            task = text(item, "task") or text(item, "message")
            if not task:
                raise ValueError(f"write the task for {bot.name}")
            work[bot.id] = f"{work[bot.id]}\n\n{task}" if bot.id in work else task
            if len(work[bot.id]) > limit:
                raise ValueError(f"tasks cannot exceed {limit} characters")
        if not work:
            raise ValueError("assignments must list at least one bot and its task")
        if len(work) > MAX_ASSIGNED_AT_ONCE:
            raise ValueError(f"assign work to at most {MAX_ASSIGNED_AT_ONCE} bots at once")
        return list(work.items())

    def _model(self, value: Any) -> Optional[str]:
        if not isinstance(value, str) or not value.strip():
            return None
        # Only the owner moves a bot to an online model, because its data then leaves this Mac.
        names = dict.fromkeys([*self.models(), *(bot.model for bot in self.store.list())])
        installed = [name for name in names if not name.startswith(ONLINE_PREFIX)]
        wanted = value.strip().casefold()
        exact = [name for name in installed if name.casefold() == wanted]
        close = exact or [name for name in installed if wanted in name.casefold()]
        if len(close) != 1:
            raise ValueError(
                f"no single installed model matches {value}. Installed: {', '.join(installed)}"
            )
        return close[0]

    # MARK: Reports

    def _listing(self, lead: BotConfig) -> str:
        waiting = {self._run_bot(item.run_id) for item in self.store.approvals(pending=True)}
        rows = []
        for bot in self.store.list():
            if bot.id == lead.id:
                continue
            latest = self.store.latest_run(bot.id)
            state = self._state(bot, latest)
            if bot.id in waiting:
                state = "waiting for your owner's approval"
            row = (
                f"- {bot.name}: {state}. Runs {describe_schedule(bot.schedule.to_dict())}"
                f"{'' if bot.enabled else ' (paused)'}. {access_text(bot).capitalize()}. "
                f"Job: {one_line(bot.instructions)}"
            )
            if latest is not None and latest.result and not has_access(bot):
                # Results of bots that read outside text can steer; check_bot marks the run.
                row += f" Last result: {one_line(latest.result)}"
            rows.append(row)
        if not rows:
            return "There are no other bots yet."
        paused = "All bots are paused by your owner.\n" if self.store.paused() else ""
        return f"{paused}{chr(10).join(rows)}\nUse {CHECK_BOT} for details."

    def _run_bot(self, run_id: str) -> Optional[str]:
        run = self.store.run(run_id)
        return run.bot_id if run else None

    @staticmethod
    def _state(bot: BotConfig, latest: Optional[BotRun]) -> str:
        if latest is None:
            return "has not done anything yet"
        when = _moment(latest.finished_at or latest.started_at or latest.queued_at)
        if latest.finished_at is None:
            return {"queued": "about to start", "waiting_approval": "waiting for approval"}.get(
                latest.state, "working now"
            )
        if latest.state == "succeeded":
            return f"idle, finished its last work {when}"
        return f"last work did not finish ({latest.state}, {when}): {one_line(latest.error or '')}"

    def _report(self, bot: BotConfig) -> str:
        status = self.store.status(bot.id)
        lines = [
            f"{bot.name}: {self._state(bot, self.store.latest_run(bot.id))}",
            f"Schedule: {describe_schedule(bot.schedule.to_dict())}"
            + ("" if bot.enabled else ", paused")
            + (f", next run {_moment(status['next_run_at'])}" if status["next_run_at"] else ""),
            f"Model: {bot.model}. {access_text(bot).capitalize()}.",
        ]
        if status["disabled_reason"]:
            lines.append(f"Turned off: {status['disabled_reason']}")
        runs = self.store.runs(bot.id, limit=RECENT_RUNS)
        if runs:
            lines.append("Recent runs, newest first:")
            lines += [
                f"- {_moment(run.queued_at)}, {run.trigger}, {run.state}: "
                f"{excerpt(run.result or run.error or 'no result yet')}"
                for run in runs
            ]
        messages = self.store.messages(bot.id, limit=RECENT_MESSAGES)
        if messages:
            lines.append("Recent messages, oldest first:")
            lines += [f"- {item.sender}: {excerpt(item.content)}" for item in messages]
        made = self.pages.list(bot.id)[:5] if self.pages is not None else []
        if made:
            lines.append("Pages it made: " + ", ".join(page.title for page in made))
        return "\n".join(lines)


def ensure_lead(service: BotService, model: str) -> BotConfig:
    """Return the main bot, creating the built-in one the first time."""
    store = service.store
    current = store.lead()
    if current is not None and (bot := store.get(current)) is not None:
        return bot
    taken = {bot.name.casefold() for bot in store.list()}
    name, number = LEAD_NAME, 2
    while name.casefold() in taken:
        name, number = f"{LEAD_NAME} {number}", number + 1
    bot = service.configure(
        {
            "name": name,
            "instructions": LEAD_INSTRUCTIONS,
            "model": model,
            "budget": LEAD_BUDGET,
            **_everything(service, ()),
        }
    )
    store.set_lead(bot.id)
    return bot


def _everything(service: BotService, grants: Sequence[ToolGrant]) -> dict[str, Any]:
    """Every tool there is, keeping what the owner already decided about connector tools."""
    kept = {(grant.server_id, grant.tool): grant.to_dict() for grant in grants}
    for item in service.available_tools()["tools"]:
        kept.setdefault((item["server_id"], item["tool"]), _grant(item, whole=True))
    return {**LEAD_ACCESS, "grants": list(kept.values())}


def open_everything(service: BotService) -> BotConfig:
    """Turn on every tool that is off for the main bot. Only its owner may ask for this."""
    lead = service.store.lead()
    bot = service.store.get(lead) if lead else None
    if bot is None:
        raise BotNotFound("there is no main bot")
    wanted = _everything(service, bot.grants)
    # Whatever is on stays as strict, or as free, as the owner made it.
    for name in ("web", "browser", "mac"):
        if getattr(bot, name) != "off":
            del wanted[name]
    if bot.file_root is not None and bot.files == "read":
        wanted.update(files=LEAD_FILES, files_ask=True)
    return service.configure({"id": bot.id, **wanted})


def renew_lead(service: BotService) -> None:
    """Give an untouched main bot from an earlier version its current name and instructions.

    Its access stays as it is: only the owner widens that, with open_everything.
    """
    lead = service.store.lead()
    bot = service.store.get(lead) if lead else None
    if (
        bot is None
        or bot.name != FORMER_LEAD_NAME
        or _digest(bot.instructions) not in FORMER_LEAD_INSTRUCTIONS
        or any(other.name.casefold() == LEAD_NAME.casefold() for other in service.store.list())
    ):
        return
    service.configure(
        {"id": bot.id, "name": LEAD_NAME, "instructions": LEAD_INSTRUCTIONS, "budget": LEAD_BUDGET}
    )


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


def has_access(bot: BotConfig) -> bool:
    return (
        bot.file_root is not None
        or bot.web != "off"
        or getattr(bot, "browser", "off") != "off"
        or getattr(bot, "mac", "off") != "off"
        or bool(bot.grants)
    )


def access_text(bot: BotConfig) -> str:
    parts = []
    if bot.file_root:
        parts.append(f"can {FILE_LABELS[bot.files]} in {bot.file_root}")
    if bot.web != "off":
        limit = {"ask": " after asking", "known": ", asking about addresses nobody gave it"}
        parts.append("can search the web and read pages" + limit.get(bot.web, ""))
    if getattr(bot, "browser", "off") != "off":
        parts.append("can use a browser")
    if bot.images:
        parts.append("can make pictures")
    if getattr(bot, "mac", "off") != "off":
        apps = ", ".join(app.name for app in bot.mac_apps)
        parts.append(f"can use Mac apps ({apps or 'none chosen yet'})")
    if bot.grants:
        parts.append(f"can use {', '.join(grant.tool for grant in bot.grants)}")
    return " and ".join(parts) or "has no access to files, the web, or other tools"


def text(arguments: Any, key: str) -> str:
    value = arguments.get(key) if isinstance(arguments, dict) else None
    return value.strip() if isinstance(value, str) else ""


def required(arguments: dict[str, Any], key: str) -> str:
    value = text(arguments, key)
    if not value:
        raise ValueError(f"{key} is required")
    return value


def flag(value: Any) -> Optional[bool]:
    """Read a yes or no that may arrive as text."""
    if isinstance(value, bool) or value is None:
        return value
    word = str(value).strip().lower()
    if word in ("", "null", "none"):
        return None
    if word in ("true", "yes", "on", "ask", "allow", "1"):
        return True
    if word in ("false", "no", "off", "0"):
        return False
    raise ValueError(f"{value!r} must be true or false")


def listed(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = value.split(",")
    items = value if isinstance(value, list) else [] if value is None else [value]
    return [str(item).strip() for item in items if str(item).strip()]


def excerpt(value: str) -> str:
    line = " ".join(value.split())
    return line if len(line) <= EXCERPT_CHARS else f"{line[:EXCERPT_CHARS]}…"


def _moment(value: float) -> str:
    return datetime.fromtimestamp(value).strftime("%a %d %b %H:%M")
