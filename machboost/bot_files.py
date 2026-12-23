"""Let a bot change files and run commands in its folder, as far as its owner allows.

Every edit is worked out first, so that the owner approves the change itself and not what
the bot says about it. It is kept afterwards and can be taken back. Commands always run in
the sandbox. There is no way to turn that off for a bot.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence
import uuid

from .bots import (
    DAY_SECONDS,
    SEARCH_TOOL,
    TEAMMATE_TRIGGER,
    BotConfig,
    BotConflict,
    BotNotFound,
    BotRun,
    BotStore,
    BotToolUnavailable,
    ToolCheck,
    ToolResult,
    _call_parts as call_parts,
    _is_secret as is_secret,
    opened_workspace,
)
from .coding import CodingWorkspace, FileChange, Prepared
from .coding_files import read_inside, remove_inside, write_inside
from .coding_tools import COMMAND, EDIT, coding_tools
from .documents import TEXT_SUFFIXES, DocumentDesk
from .sandbox import Access, project_sandbox
from .sandbox_grants import NoGrants

READ_FILE, RUN_COMMAND, GIT_DIFF = "read_file", "run_command", "git_diff"
EDIT_TOOLS = ("replace_in_file", "write_file", "delete_file")
RUN_TOOLS = (RUN_COMMAND, GIT_DIFF)
# Approvals name a connector; these tools are built in.
FILES_SERVER_ID = "files"
FILE_CHANGE_PREFIX = "file_"
CHANGES_KEPT_SECONDS = 30 * DAY_SECONDS
# An approval shows the whole change, and nobody reads more than this.
MAX_SHOWN_CHARS = 60_000
MAX_COMMAND_CHARS = 4_000
MAX_OPEN_RUNS = 16
MAX_LISTED_CHANGES = 100
# Whoever edits a table or a web page has to see it as it is.
DOCUMENTS = DocumentDesk(search_tool=SEARCH_TOOL["function"]["name"], leaves=TEXT_SUFFIXES)
RETRY_HINT = (
    "\nIf your task cannot be done without it, call the same command once more: your owner is then "
    "asked to allow it."
)

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS bot_file_changes (
        id TEXT PRIMARY KEY,
        bot_id TEXT NOT NULL REFERENCES bots(id) ON DELETE CASCADE,
        run_id TEXT NOT NULL,
        folder TEXT NOT NULL,
        path TEXT NOT NULL,
        before BLOB,
        after BLOB,
        created_at REAL NOT NULL,
        undone_at REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS bot_file_changes_recent ON bot_file_changes(bot_id, created_at)",
)


@dataclass(frozen=True)
class SavedChange:
    """One file a bot changed, with what is needed to take it back."""

    id: str
    bot_id: str
    run_id: str
    folder: str
    path: str
    before: Optional[bytes]
    after: Optional[bytes]
    created_at: float
    undone_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        values = {key: value for key, value in asdict(self).items() if key not in {"before", "after"}}
        return {
            **values,
            "patch": FileChange(self.path, self.before, self.after).patch(),
            "can_undo": self.undone_at is None,
        }


class FileChangeLog(Protocol):
    def record(self, bot: BotConfig, run: BotRun, change: FileChange, *, now: float) -> SavedChange: ...

    def get(self, change_id: str) -> Optional[SavedChange]: ...

    def list(self, *, bot_id: Optional[str] = None, run_id: Optional[str] = None) -> list[SavedChange]: ...

    def mark_undone(self, change_id: str, *, now: float) -> bool: ...


class SQLiteFileChangeLog:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser()
        with closing(self._connect()) as connection, connection:
            for statement in SCHEMA:
                connection.execute(statement)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def record(self, bot: BotConfig, run: BotRun, change: FileChange, *, now: float) -> SavedChange:
        saved = SavedChange(
            f"{FILE_CHANGE_PREFIX}{uuid.uuid4().hex}", bot.id, run.id, str(bot.file_root), change.path,
            change.before, change.after, now,
        )
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "DELETE FROM bot_file_changes WHERE created_at < ?", (now - CHANGES_KEPT_SECONDS,)
            )
            connection.execute(
                "INSERT INTO bot_file_changes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", tuple(asdict(saved).values())
            )
        return saved

    def get(self, change_id: str) -> Optional[SavedChange]:
        return next(iter(self._rows("SELECT * FROM bot_file_changes WHERE id = ?", change_id)), None)

    def list(self, *, bot_id: Optional[str] = None, run_id: Optional[str] = None) -> list[SavedChange]:
        return self._rows(
            "SELECT * FROM bot_file_changes WHERE (? IS NULL OR bot_id = ?) AND (? IS NULL OR run_id = ?) "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            bot_id, bot_id, run_id, run_id, MAX_LISTED_CHANGES,
        )

    def mark_undone(self, change_id: str, *, now: float) -> bool:
        with closing(self._connect()) as connection, connection:
            return bool(
                connection.execute(
                    "UPDATE bot_file_changes SET undone_at = ? WHERE id = ? AND undone_at IS NULL",
                    (now, change_id),
                ).rowcount
            )

    def _rows(self, query: str, *values: Any) -> list[SavedChange]:
        with closing(self._connect()) as connection:
            return [SavedChange(**dict(row)) for row in connection.execute(query, values)]


class FileTools:
    """Editing and running for bots that may do more than read."""

    answers: frozenset[str] = frozenset()

    def __init__(
        self,
        store: BotStore,
        changes: FileChangeLog,
        *,
        stopping: Callable[[str], Optional[threading.Event]] = lambda _run_id: None,
        own_ports: Iterable[int] = (),
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.changes = changes
        self.stopping = stopping
        self.own_ports = tuple(own_ports)
        self.wall_clock = wall_clock
        # By run, because a bot has to have read a file before it may replace it.
        self._workspaces: OrderedDict[str, CodingWorkspace] = OrderedDict()
        # What the sandbox refused, by run and command, until the owner is asked about it.
        self._refused: dict[tuple[str, str], tuple[Access, ...]] = {}
        self._lock = threading.Lock()

    # MARK: Run tools

    def definitions(self, bot: BotConfig, run: BotRun) -> list[dict[str, Any]]:
        names = self._names(bot)
        return [_for_bots(tool) for tool in coding_tools() if tool["function"]["name"] in names]

    def check(self, bot: BotConfig, run: BotRun, call: dict[str, Any]) -> Optional[ToolCheck]:
        name, arguments = call_parts(call)
        if name not in (READ_FILE, *EDIT_TOOLS, *RUN_TOOLS):
            return None
        if name == READ_FILE and not self._names(bot):
            return None
        if name != READ_FILE and name not in self._names(bot):
            return ToolCheck("deny", "this bot may not change files or run commands")
        if not isinstance(arguments, dict):
            return ToolCheck("deny", "tool arguments must be a JSON object")
        try:
            prepared = self._prepared(bot, run, call)
        except BotToolUnavailable as exc:
            return ToolCheck("deny", str(exc))
        if self._touches_secret(bot, prepared):
            return ToolCheck("deny", "bots cannot open files that usually hold passwords or keys")
        if prepared.error or prepared.effect not in (EDIT, COMMAND):
            # Mistakes are reported by execute, for the bot to correct.
            return ToolCheck("allow")
        if len(prepared.description) > MAX_SHOWN_CHARS:
            return ToolCheck("deny", "this change is too large to be reviewed; make smaller ones")
        extra = self._refused.get((run.id, prepared.title), ())
        asks = bot.files_ask or bool(extra) or run.trigger == TEAMMATE_TRIGGER
        title, _, change = prepared.description.partition("\n")
        shown = {"action": title, "folder": bot.file_root}
        if change:
            shown["change"] = change
        if extra:
            shown["also let it, this once"] = [access.title for access in extra]
        return ToolCheck(
            "ask" if asks else "allow",
            request={
                "bot_id": bot.id,
                "call_id": str(call.get("id") or ""),
                "server_id": FILES_SERVER_ID,
                "tool": name,
                "effect": "write",
                # Stands for exactly this change to exactly these contents.
                "fingerprint": prepared.token,
                "arguments": shown,
                "summary": f"Wants to {title[:1].lower()}{title[1:]}",
            },
        )

    def execute(
        self, bot: BotConfig, run: BotRun, call: dict[str, Any], *, approved: bool = False
    ) -> ToolResult:
        check = self.check(bot, run, call)
        if check is None or check.action == "deny" or (check.action == "ask" and not approved):
            return ToolResult(f"Denied: {(check and check.reason) or 'approval is required'}", "denied")
        workspace = self._workspace(bot, run)
        prepared = self._prepared(bot, run, call)
        extra = self._refused.pop((run.id, prepared.title), ())
        try:
            if prepared.effect == COMMAND:
                return self._run(workspace, run, prepared, extra)
            execution = workspace.run(prepared)
        finally:
            # Nothing a command started may outlive it, and an idle bot needs no sandbox.
            workspace.rest()
        for change in execution.changes if execution.status == "done" else ():
            self.changes.record(bot, run, change, now=self.wall_clock())
        return ToolResult(self._shortened(execution.content), execution.status)

    def _run(
        self, workspace: CodingWorkspace, run: BotRun, prepared: Prepared, extra: Sequence[Access]
    ) -> ToolResult:
        if not workspace.sandbox.active:
            return ToolResult("Denied: this system has no sandbox, so bots cannot run commands", "denied")
        for access in extra:
            workspace.sandbox.allow(access, for_project=False)
        execution = workspace.run(prepared, cancel=self.stopping(run.id))
        wanted = tuple(item.access for item in execution.blocked if item.allowable)
        content = self._shortened(execution.content)
        if wanted and execution.status != "done":
            self._refused[(run.id, prepared.title)] = wanted
            content += RETRY_HINT
        if workspace.runner.running():
            content += "\nWhat it left running was stopped. Start and use a server in one command."
        return ToolResult(content, execution.status)

    # MARK: Taking changes back

    def undo(self, change_id: str) -> SavedChange:
        change = self.changes.get(change_id)
        if change is None:
            raise BotNotFound("change was not found")
        if change.undone_at is not None:
            raise BotConflict("this change was already undone", reason="change_closed")
        root = Path(change.folder)
        path = root / change.path
        if not root.is_dir() or root.resolve() != root:
            raise BotConflict("the folder moved or is missing", reason="change_closed")
        try:
            current: Optional[bytes] = read_inside(root, path)
        except FileNotFoundError:
            current = None
        except OSError as exc:
            raise BotConflict(f"{change.path} cannot be opened", reason="file_changed") from exc
        if current != change.after:
            raise BotConflict(
                f"{change.path} changed since, so undoing would lose newer work", reason="file_changed"
            )
        if change.before is None:
            remove_inside(root, path)
        else:
            write_inside(root, path, change.before)
        self.changes.mark_undone(change_id, now=self.wall_clock())
        return self.changes.get(change_id) or change

    # MARK: Details

    @staticmethod
    def _names(bot: BotConfig) -> tuple[str, ...]:
        if bot.file_root is None:
            return ()
        return {"edit": EDIT_TOOLS, "run": (*EDIT_TOOLS, *RUN_TOOLS)}.get(bot.files, ())

    def _workspace(self, bot: BotConfig, run: BotRun) -> CodingWorkspace:
        root = str(bot.file_root)
        with self._lock:
            workspace = self._workspaces.pop(run.id, None)
            if workspace is None or str(workspace.root) != root:
                # What the owner allowed for their own work in this folder is not for bots.
                sandbox = project_sandbox(Path(root), own_ports=self.own_ports, grants=NoGrants())
                workspace = opened_workspace(root, permission_mode="bypass", sandbox=sandbox, documents=DOCUMENTS)
            self._workspaces[run.id] = workspace
            while len(self._workspaces) > MAX_OPEN_RUNS:
                old, _ = self._workspaces.popitem(last=False)
                self._refused = {key: value for key, value in self._refused.items() if key[0] != old}
            return workspace

    def _prepared(self, bot: BotConfig, run: BotRun, call: dict[str, Any]) -> Prepared:
        name, arguments = call_parts(call)
        workspace = self._workspace(bot, run)
        if name == RUN_COMMAND and isinstance(arguments, dict):
            # A bot stops working when it replies, so nothing may be left running.
            arguments = {key: value for key, value in arguments.items() if key != "background"}
            if len(str(arguments.get("command") or "")) > MAX_COMMAND_CHARS:
                raise BotToolUnavailable("this command is too long to be reviewed; put it in a file")
        return workspace.prepare({"id": call.get("id"), "function": {"name": name, "arguments": arguments}})

    @staticmethod
    def _touches_secret(bot: BotConfig, prepared: Prepared) -> bool:
        if prepared.effect == COMMAND:
            return False
        root = Path(str(bot.file_root))
        return prepared.sensitive or any(is_secret(root, change.path) for change in prepared.changes)

    def _shortened(self, text: str) -> str:
        """Keep both ends. What went wrong is usually said last."""
        limit = self.store.settings().max_tool_output_chars - len(RETRY_HINT) - 100
        if len(text) <= limit:
            return text
        half = limit // 2
        return f"{text[:half]}\n... {len(text) - 2 * half} characters left out ...\n{text[-half:]}"


def _for_bots(tool: dict[str, Any]) -> dict[str, Any]:
    """Offer a coding tool without the options bots do not have."""
    function = tool["function"]
    if function["name"] != RUN_COMMAND:
        return tool
    parameters = function["parameters"]
    properties = {key: value for key, value in parameters["properties"].items() if key != "background"}
    description = (
        "Run a shell command in your folder, such as its tests. It runs in a sandbox: it can only change "
        "this folder and only reach package registries."
    )
    return {
        **tool,
        "function": {**function, "description": description, "parameters": {**parameters, "properties": properties}},
    }

