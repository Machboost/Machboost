"""Interactive pages that bots make for their owner.

A page is untrusted: a bot may have written it after reading something hostile. It is
always shown inside a sandboxed frame with its own origin, under a policy that allows
inline scripts and nothing from any network, including this server.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
from functools import lru_cache
from html import escape, unescape
from importlib import resources
import json
from pathlib import Path
import re
import secrets
import sqlite3
import time
from typing import Any, Callable, Iterator, Optional, Protocol

from .bots import (
    BotConfig,
    BotConflict,
    BotNotFound,
    BotRun,
    ToolCheck,
    ToolResult,
    _call_parts as call_parts,
    _function as function_tool,
)

SHOW_DASHBOARD = "show_dashboard"
SHOW_PAGE = "show_page"
OPEN_PAGE = "open_my_page"
SHARE_PATH = "/p/"
KINDS = ("html", "dashboard")

PAGE_CSP = "; ".join(
    (
        "default-src 'none'",
        "script-src 'unsafe-inline'",
        "style-src 'unsafe-inline'",
        "img-src data: blob:",
        "font-src data:",
        "media-src data: blob:",
        "connect-src 'none'",
        "worker-src 'none'",
        # The page's own frame starts from srcdoc, which this does not affect. It does
        # stop the page from sending its frame, and so its data, to an address.
        "frame-src 'none'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'none'",
    )
)
# A shared link opens in someone's browser, where headers can add what a tag cannot.
SHARE_HEADERS = {
    "Content-Security-Policy": f"{PAGE_CSP}; frame-ancestors 'none'; sandbox allow-scripts allow-forms",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-DNS-Prefetch-Control": "off",
    "X-Robots-Tag": "noindex",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}
# A direct connection between browsers is the one network feature no policy covers.
CLOSE_SIDE_DOORS = (
    "for(const name of ['RTCPeerConnection','webkitRTCPeerConnection','RTCDataChannel'])"
    "try{Object.defineProperty(window,name,{value:undefined})}catch{}"
)
EXTERNAL_CODE = re.compile(
    r"<script[^>]*\ssrc\s*=\s*[\"']?(?!data:)([^\s\"'>]+)"
    r"|<link[^>]*\shref\s*=\s*[\"']?(https?:[^\s\"'>]+)"
    r"|\bimport\s*\(?[^;\n]*?[\"'](https?:[^\"']+)",
    re.IGNORECASE,
)

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS bot_pages (
        id TEXT PRIMARY KEY,
        bot_id TEXT NOT NULL REFERENCES bots(id) ON DELETE CASCADE,
        run_id TEXT,
        title TEXT NOT NULL,
        kind TEXT NOT NULL,
        source TEXT NOT NULL,
        version INTEGER NOT NULL,
        share_token TEXT UNIQUE,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS bot_pages_recent ON bot_pages(bot_id, updated_at)",
)


@dataclass(frozen=True)
class PageLimits:
    max_source_bytes: int = 400_000
    max_pages_per_bot: int = 100
    max_title_chars: int = 120
    # What a model can read back whole; a longer page cannot be edited faithfully.
    max_readable_chars: int = 11_000


@dataclass(frozen=True)
class BotPage:
    id: str
    bot_id: str
    run_id: Optional[str]
    title: str
    kind: str
    source: str
    version: int
    share_token: Optional[str]
    created_at: float
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        """Everything but the source, which is only useful rendered."""
        values = asdict(self)
        values.pop("source")
        token = values.pop("share_token")
        return {
            **values,
            "bytes": len(self.source.encode("utf-8")),
            "shared": token is not None,
            "share_path": f"{SHARE_PATH}{token}" if token else None,
        }


class PageStore(Protocol):
    def save(
        self,
        bot_id: str,
        *,
        title: str,
        kind: str,
        source: str,
        now: float,
        run_id: Optional[str] = None,
        page_id: Optional[str] = None,
    ) -> BotPage: ...

    def get(self, page_id: str) -> Optional[BotPage]: ...

    def list(self, bot_id: Optional[str] = None) -> list[BotPage]: ...

    def shared(self, token: str) -> Optional[BotPage]: ...

    def share(self, page_id: str, shared: bool) -> BotPage: ...

    def delete(self, page_id: str) -> bool: ...


class SQLitePageStore:
    """Pages in the bots' own database, so deleting a bot deletes its pages."""

    def __init__(self, path: Path | str, *, limits: PageLimits = PageLimits()) -> None:
        self.path = Path(path).expanduser()
        self.limits = limits
        with closing(self._connect()) as connection, connection:
            for statement in SCHEMA:
                connection.execute(statement)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _rows(self, query: str, *values: Any) -> list[BotPage]:
        with closing(self._connect()) as connection:
            return [BotPage(**dict(row)) for row in connection.execute(query, values)]

    def save(
        self,
        bot_id: str,
        *,
        title: str,
        kind: str,
        source: str,
        now: float,
        run_id: Optional[str] = None,
        page_id: Optional[str] = None,
    ) -> BotPage:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of: {', '.join(KINDS)}")
        title = " ".join(str(title or "").split())
        if not title:
            raise ValueError("a page needs a title")
        if len(title) > self.limits.max_title_chars:
            raise ValueError(f"titles cannot exceed {self.limits.max_title_chars} characters")
        if len(source.encode("utf-8")) > self.limits.max_source_bytes:
            raise ValueError(f"pages cannot exceed {self.limits.max_source_bytes} bytes")
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if page_id is not None:
                changed = connection.execute(
                    "UPDATE bot_pages SET title = ?, kind = ?, source = ?, run_id = ?, "
                    "version = version + 1, updated_at = ? WHERE id = ? AND bot_id = ?",
                    (title, kind, source, run_id, now, page_id, bot_id),
                )
                if not changed.rowcount:
                    raise BotNotFound("page was not found")
            else:
                count = connection.execute(
                    "SELECT COUNT(*) FROM bot_pages WHERE bot_id = ?", (bot_id,)
                ).fetchone()[0]
                if count >= self.limits.max_pages_per_bot:
                    # Never drop one silently: its owner may still be using it.
                    raise BotConflict(
                        f"this bot already has {count} pages; replace or delete one first",
                        reason="page_limit",
                    )
                page_id = f"page_{secrets.token_hex(5)}"
                try:
                    connection.execute(
                        "INSERT INTO bot_pages (id, bot_id, run_id, title, kind, source, "
                        "version, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
                        (page_id, bot_id, run_id, title, kind, source, now, now),
                    )
                except sqlite3.IntegrityError as exc:
                    raise BotNotFound("bot was not found") from exc
        page = self.get(page_id)
        if page is None:
            raise BotNotFound("page was not found")
        return page

    def get(self, page_id: str) -> Optional[BotPage]:
        return next(iter(self._rows("SELECT * FROM bot_pages WHERE id = ?", page_id)), None)

    def list(self, bot_id: Optional[str] = None) -> list[BotPage]:
        return self._rows(
            "SELECT * FROM bot_pages WHERE ? IS NULL OR bot_id = ? "
            "ORDER BY updated_at DESC, rowid DESC",
            bot_id,
            bot_id,
        )

    def shared(self, token: str) -> Optional[BotPage]:
        if not token:
            return None
        return next(
            iter(self._rows("SELECT * FROM bot_pages WHERE share_token = ?", token)), None
        )

    def share(self, page_id: str, shared: bool) -> BotPage:
        """Turn the link on or off. An old link stays dead once it was off."""
        page = self.get(page_id)
        if page is None:
            raise BotNotFound("page was not found")
        if shared and page.share_token:
            return page
        token = secrets.token_urlsafe(32) if shared else None
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE bot_pages SET share_token = ? WHERE id = ?", (token, page_id)
            )
        return self.get(page_id) or page

    def delete(self, page_id: str) -> bool:
        with closing(self._connect()) as connection, connection:
            return bool(
                connection.execute("DELETE FROM bot_pages WHERE id = ?", (page_id,)).rowcount
            )


@lru_cache(maxsize=None)
def _kit(name: str) -> str:
    return resources.files(__package__).joinpath(name).read_text(encoding="utf-8")


def _without_preamble(html: str) -> str:
    """Our policy must be the first thing the parser sees, so drop the page's own start."""
    html = re.sub(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", r"\1", html, flags=re.DOTALL)
    return re.sub(r"^\s*(<!--.*?-->\s*|<![^>]*>\s*|<\?[^>]*>\s*)*", "", html, flags=re.DOTALL)


def page_document(page: BotPage) -> str:
    """One self-contained file that is safe to open anywhere."""
    policy = f'<meta http-equiv="Content-Security-Policy" content="{escape(PAGE_CSP)}">'
    head = (
        f'<!DOCTYPE html>{policy}<meta charset="utf-8">'
        '<meta http-equiv="x-dns-prefetch-control" content="off">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(page.title)}</title>"
    )
    if page.kind == "dashboard":
        # Escaped so that text inside the data cannot close the script.
        data = json.dumps(json.loads(page.source)).replace("<", "\\u003c")
        content = f"<body><script>MachBoost.dashboard({data})</script>"
    else:
        content = _without_preamble(page.source)
    inner = (
        f"{head}<style>{_kit('page_kit.css')}</style>"
        f"<script>{CLOSE_SIDE_DOORS}</script><script>{_kit('page_kit.js')}</script>{content}"
    )
    return (
        f"{head}<style>html,body{{margin:0;height:100%}}"
        "iframe{display:block;border:0;width:100%;height:100%}</style>"
        f'<iframe title="{escape(page.title)}" sandbox="allow-scripts allow-forms" '
        f'referrerpolicy="no-referrer" srcdoc="{escape(inner)}"></iframe>'
    )


_TEXT = {"type": "string"}
_PAGE_ID = {
    "type": "string",
    "description": "The id of an earlier page of yours, to update it instead of making a new one.",
}
DASHBOARD_TOOL = function_tool(
    SHOW_DASHBOARD,
    "Show your owner a dashboard of numbers as an interactive page: key figures, charts, and "
    "tables. Use it when they ask for a dashboard, chart, graph, or report. Use only real "
    "numbers you were given or looked up.",
    {
        "type": "object",
        "properties": {
            "title": _TEXT,
            "text": {"type": "string", "description": "One or two sentences on what it shows."},
            "stats": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"label": _TEXT, "value": _TEXT, "note": _TEXT},
                    "required": ["label", "value"],
                },
            },
            "charts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": _TEXT,
                        "type": {"type": "string", "enum": ["bar", "line", "area", "pie"]},
                        "unit": {"type": "string", "description": "Such as $ or %."},
                        "labels": {"type": "array", "items": _TEXT},
                        "series": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": _TEXT,
                                    "values": {"type": "array", "items": {"type": "number"}},
                                },
                                "required": ["name", "values"],
                            },
                        },
                    },
                    "required": ["title", "type", "labels", "series"],
                },
            },
            "tables": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": _TEXT,
                        "columns": {"type": "array", "items": _TEXT},
                        "rows": {
                            "type": "array",
                            "items": {"type": "array", "items": _TEXT},
                        },
                    },
                    "required": ["columns", "rows"],
                },
            },
            "page_id": _PAGE_ID,
        },
        "required": ["title"],
    },
)
PAGE_TOOL = function_tool(
    SHOW_PAGE,
    "Show your owner an interactive web page you write: a calculator, game, tracker, form, or "
    "diagram. For numbers and charts use show_dashboard instead. Send one HTML document with "
    "all style and script inline. It works offline: nothing loads from the internet and "
    "nothing is saved. Text, inputs, buttons, and tables are already styled for light and dark "
    "mode, so write little CSS and take colors only from --text, --muted, --surface, --line, "
    "--accent. MachBoost.chart(element, {type, title, labels, series}) draws a chart.",
    {
        "type": "object",
        "properties": {"title": _TEXT, "html": _TEXT, "page_id": _PAGE_ID},
        "required": ["title", "html"],
    },
)


def _offering_pages(tool: dict[str, Any], listed: str) -> dict[str, Any]:
    """Name the pages there are where the model decides between new and changed."""
    function = tool["function"]
    parameters = function["parameters"]
    page_id = {
        **_PAGE_ID,
        "description": "To change or add to a page you already made, send the whole new "
        f"version with its id here. Leave out only for a new page. {listed}",
    }
    return {
        **tool,
        "function": {
            **function,
            "parameters": {
                **parameters,
                "properties": {"page_id": page_id, **{
                    key: value
                    for key, value in parameters["properties"].items()
                    if key != "page_id"
                }},
            },
        },
    }


# Runs that gave up on a change leave an entry behind.
MAX_CHANGING = 100


class PageTools:
    """The tools a bot uses to show pages. They reach nothing but the page itself."""

    # Text sent along with one of these is the answer, not a plan.
    answers = frozenset({SHOW_DASHBOARD, SHOW_PAGE})

    def __init__(
        self, pages: PageStore, *, limits: PageLimits = PageLimits(),
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.pages = pages
        self.limits = limits
        self.wall_clock = wall_clock
        # The page a run has said it is changing, until it saves something.
        self._changing: dict[str, str] = {}

    def definitions(self, bot: BotConfig, run: BotRun) -> list[dict[str, Any]]:
        if not bot.pages:
            return []
        made = self.pages.list(bot.id)[:10]
        if not made:
            return [DASHBOARD_TOOL, PAGE_TOOL]
        listed = "; ".join(f"{page.id} is {page.title!r}" for page in made)
        tools = [_offering_pages(tool, listed) for tool in (DASHBOARD_TOOL, PAGE_TOOL)]
        return [
            *tools,
            function_tool(
                OPEN_PAGE,
                "Read a page you made earlier, before you change it.",
                {
                    "type": "object",
                    "properties": {"page_id": _TEXT},
                    "required": ["page_id"],
                },
            ),
        ]

    def check(self, bot: BotConfig, run: BotRun, call: dict[str, Any]) -> Optional[ToolCheck]:
        name, arguments = call_parts(call)
        if name not in (SHOW_DASHBOARD, SHOW_PAGE, OPEN_PAGE):
            return None
        if not bot.pages:
            return ToolCheck("deny", "this bot may not make pages")
        if not isinstance(arguments, dict):
            return ToolCheck("deny", "tool arguments must be a JSON object")
        return ToolCheck("allow")

    def execute(
        self, bot: BotConfig, run: BotRun, call: dict[str, Any], *, approved: bool = False
    ) -> ToolResult:
        name, arguments = call_parts(call)
        page_id = str(arguments.get("page_id") or "").strip() or None
        if page_id is not None:
            made = self.pages.get(page_id)
            if made is None or made.bot_id != bot.id:
                own = self.pages.list(bot.id)
                # A made-up id still says that a page is to change. With one page, it is clear which.
                made = own[0] if len(own) == 1 else None
            if made is None:
                known = ", ".join(page.id for page in self.pages.list(bot.id)[:10])
                hint = f"Your pages: {known}." if known else "Leave page_id out for a new page."
                return ToolResult(f"You have no page {page_id}. {hint}", "error")
            page_id = made.id
            if name == OPEN_PAGE:
                return self._open(made)
            if len(self._changing) >= MAX_CHANGING:
                self._changing.clear()
            self._changing[run.id] = page_id
        elif name == OPEN_PAGE:
            return ToolResult("page_id is required", "error")
        if name == SHOW_DASHBOARD:
            kind, source = "dashboard", json.dumps(dashboard_spec(arguments), ensure_ascii=False)
        else:
            kind, source = "html", page_source(arguments.get("html"))
        title = " ".join(str(arguments.get("title") or "").split()) or suggested_title(
            kind, source
        )
        if page_id is None:
            # Models forget the id of a page they were asked to change, but not its name.
            page_id = next(
                (made.id for made in self.pages.list(bot.id) if same_title(made.title, title)),
                self._changing.get(run.id),
            )
            if page_id is not None and self.pages.get(page_id) is None:
                page_id = None
        page = self.pages.save(
            bot.id,
            title=title,
            kind=kind,
            source=source,
            now=self.wall_clock(),
            run_id=run.id,
            page_id=page_id,
        )
        self._changing.pop(run.id, None)
        return ToolResult(
            f"The {'new version of the ' if page.version > 1 else ''}page “{page.title}” "
            f"({page.id}) is on screen now. Say in one sentence what it shows, speaking to "
            "your owner as “you”. Do not repeat its contents or invent a link."
        )

    def _open(self, page: BotPage) -> ToolResult:
        if len(page.source) > self.limits.max_readable_chars:
            return ToolResult("This page is too long to read back. Make a new one.", "error")
        return ToolResult(f"{page.title} ({page.kind})\n{page.source}")


def suggested_title(kind: str, source: str) -> str:
    if kind == "dashboard":
        spec = json.loads(source)
        parts = [*spec["charts"], *spec["tables"], *spec["stats"]]
        names = [str(part.get("title") or part.get("label") or "").strip() for part in parts]
        return next(filter(None, names), "Dashboard")
    found = re.search(r"<(title|h1)[^>]*>(.*?)</\1>", source, re.IGNORECASE | re.DOTALL)
    return unescape(re.sub(r"<[^>]*>", "", found[2])).strip() if found else "Page"


def same_title(first: str, second: str) -> bool:
    def words(title: str) -> list[str]:
        found = re.findall(r"\w+", title.casefold())
        return [word for word in found if word not in ("dashboard", "page", "report")] or found

    return words(first) == words(second)


def page_source(value: Any) -> str:
    html = value.strip() if isinstance(value, str) else ""
    if "<" not in html:
        raise ValueError("html must be a complete HTML document")
    outside = [next(filter(None, match)) for match in EXTERNAL_CODE.findall(html)]
    if outside:
        raise ValueError(
            f"the page would load {outside[0][:200]}, but pages work offline. Write the script "
            "and style inline, and use MachBoost.chart for charts"
        )
    return html


def dashboard_spec(arguments: dict[str, Any]) -> dict[str, Any]:
    """Keep what the page can draw, and say what is missing in words a model can act on."""
    spec: dict[str, Any] = {
        "title": str(arguments.get("title") or ""),
        "text": str(arguments.get("text") or ""),
    }
    for key in ("stats", "charts", "tables"):
        spec[key] = list(objects(arguments.get(key), key))
    if not any(spec[key] for key in ("stats", "charts", "tables")):
        raise ValueError("add at least one of stats, charts, or tables")
    for chart in spec["charts"]:
        if not re.search(r"\d", json.dumps(chart.get("series") or chart.get("values") or "")):
            raise ValueError(f"the chart {chart.get('title') or ''!r} has no values in series")
    for table in spec["tables"]:
        if not table.get("rows"):
            raise ValueError(f"the table {table.get('title') or ''!r} has no rows")
    return spec


def objects(value: Any, name: str) -> Iterator[dict[str, Any]]:
    # Small models often send nested values as JSON text, or one object without its list.
    for _ in range(2):
        if isinstance(value, str) and value.strip():
            try:
                value = json.loads(value)
            except ValueError as exc:
                raise ValueError(f"{name} must be a JSON array of objects") from exc
    if not value:
        return
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, str):
            yield from objects(item, name)
        elif isinstance(item, dict):
            yield item
        else:
            raise ValueError(f"{name} must be a JSON array of objects")
