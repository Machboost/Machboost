"""Pictures that bots make for their owner.

A picture belongs to one bot. Its details are in the bots' database and its file beside
it, so deleting the bot deletes both.
"""

from __future__ import annotations

import base64
from contextlib import closing
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Optional, Protocol

from .bots import (
    BOT_PRINCIPAL_PREFIX,
    BotConfig,
    BotConflict,
    BotNotFound,
    BotRun,
    ToolCheck,
    ToolResult,
    _call_parts as call_parts,
    _function as function_tool,
)
from .image_engine import SHAPES, ImageRequest, parse_size
from .image_service import ImageProgress, ImageService, MadeImage
from .storage import private_directory

MAKE_IMAGE = "make_image"
FOLDER_NAME = "bot-images"
OFFERED_IMAGES = 5
FILE_NAME = re.compile(r"img_[0-9a-f]{16}\.png(?:\.part)?")

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS bot_images (
        id TEXT PRIMARY KEY,
        bot_id TEXT NOT NULL REFERENCES bots(id) ON DELETE CASCADE,
        run_id TEXT,
        prompt TEXT NOT NULL,
        model TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        seed INTEGER NOT NULL,
        bytes INTEGER NOT NULL,
        created_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS bot_images_recent ON bot_images(bot_id, created_at)",
)


@dataclass(frozen=True)
class ImageStoreLimits:
    max_images_per_bot: int = 200
    max_total_bytes: int = 2_000_000_000


@dataclass(frozen=True)
class BotImage:
    id: str
    bot_id: str
    run_id: Optional[str]
    prompt: str
    model: str
    width: int
    height: int
    seed: int
    bytes: int
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BotImageStore(Protocol):
    def check_room(self, bot_id: str) -> None:
        """Raise when another picture would go over a limit."""

    def save(
        self, bot_id: str, run_id: Optional[str], prompt: str, image: MadeImage, *, now: float
    ) -> BotImage: ...

    def get(self, image_id: str) -> Optional[BotImage]: ...

    def list(self, bot_id: Optional[str] = None) -> list[BotImage]: ...

    def png(self, image_id: str) -> bytes: ...

    def delete(self, image_id: str) -> bool: ...

    def sweep(self) -> None:
        """Remove files whose bot or picture is gone."""


class FileImageStore:
    def __init__(
        self, database: Path | str, *, limits: ImageStoreLimits = ImageStoreLimits()
    ) -> None:
        self.path = Path(database).expanduser()
        self.folder = self.path.parent / FOLDER_NAME
        self.limits = limits
        self._lock = threading.RLock()
        with closing(self._connect()) as connection, connection:
            for statement in SCHEMA:
                connection.execute(statement)
        self.sweep()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _rows(self, query: str, *values: Any) -> list[BotImage]:
        with closing(self._connect()) as connection:
            return [BotImage(**dict(row)) for row in connection.execute(query, values)]

    def _file(self, image_id: str) -> Path:
        return self.folder / f"{image_id}.png"

    def check_room(self, bot_id: str) -> None:
        with closing(self._connect()) as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM bot_images WHERE bot_id = ?", (bot_id,)
            ).fetchone()[0]
            used = connection.execute("SELECT COALESCE(SUM(bytes), 0) FROM bot_images").fetchone()[0]
        # Never drop one silently: its owner may still want it.
        if count >= self.limits.max_images_per_bot:
            raise BotConflict(
                f"this bot already has {count} pictures; delete some first", reason="image_limit"
            )
        if used >= self.limits.max_total_bytes:
            raise BotConflict(
                f"pictures already use {used / 1e9:.1f} GB; delete some first", reason="image_limit"
            )

    def save(
        self, bot_id: str, run_id: Optional[str], prompt: str, image: MadeImage, *, now: float
    ) -> BotImage:
        made = BotImage(
            f"img_{secrets.token_hex(8)}", bot_id, run_id, prompt, image.model,
            image.width, image.height, image.seed, len(image.png), now,
        )
        with self._lock:
            self.check_room(bot_id)
            private_directory(self.folder)
            file = self._file(made.id)
            partial = file.with_name(f"{file.name}.part")
            try:
                with os.fdopen(
                    os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
                ) as output:
                    output.write(image.png)
                partial.replace(file)
                values = asdict(made)
                with closing(self._connect()) as connection, connection:
                    connection.execute(
                        f"INSERT INTO bot_images ({', '.join(values)}) "
                        f"VALUES ({', '.join('?' for _ in values)})",
                        tuple(values.values()),
                    )
            except sqlite3.IntegrityError as exc:
                file.unlink(missing_ok=True)
                raise BotNotFound("bot was not found") from exc
            except BaseException:
                partial.unlink(missing_ok=True)
                file.unlink(missing_ok=True)
                raise
        return made

    def get(self, image_id: str) -> Optional[BotImage]:
        return next(iter(self._rows("SELECT * FROM bot_images WHERE id = ?", image_id)), None)

    def list(self, bot_id: Optional[str] = None) -> list[BotImage]:
        return self._rows(
            "SELECT * FROM bot_images WHERE ? IS NULL OR bot_id = ? "
            "ORDER BY created_at DESC, rowid DESC",
            bot_id,
            bot_id,
        )

    def png(self, image_id: str) -> bytes:
        # Only a stored ID becomes a path, never what a request sent.
        image = self.get(image_id)
        try:
            if image is not None:
                return self._file(image.id).read_bytes()
        except OSError:
            pass
        raise BotNotFound("picture was not found")

    def delete(self, image_id: str) -> bool:
        with self._lock:
            with closing(self._connect()) as connection, connection:
                removed = connection.execute("DELETE FROM bot_images WHERE id = ?", (image_id,))
            if not removed.rowcount:
                return False
            self._file(image_id).unlink(missing_ok=True)
            return True

    def sweep(self) -> None:
        with self._lock:
            if not self.folder.is_dir():
                return
            known = {self._file(image.id).name for image in self.list()}
            for file in self.folder.iterdir():
                if FILE_NAME.fullmatch(file.name) and file.name not in known:
                    file.unlink(missing_ok=True)


@dataclass(frozen=True)
class ImageJob:
    """A picture being made, for the place in the conversation where it will appear."""

    bot_id: str
    run_id: Optional[str]
    prompt: str
    width: int
    height: int
    step: int = 0
    steps: int = 0


class _Stop(threading.Event):
    """Set when the request is cancelled or the bot is told to stop."""

    def __init__(self, cancel_event: threading.Event, stopping: Callable[[], bool]) -> None:
        super().__init__()
        self._cancel_event = cancel_event
        self._stopping = stopping

    def is_set(self) -> bool:
        return self._cancel_event.is_set() or self._stopping()


_MAKE = (
    "Make a picture for your owner on this Mac: a photo, illustration, logo, or poster. Use it "
    "when they ask for an image or picture. Describe the whole picture in English in one "
    "detailed paragraph: subject, setting, style, light, and colors. Put words that must appear "
    "in it in double quotes. It takes about a minute."
)
_PROPERTIES = {
    "prompt": {"type": "string", "description": "What the picture shows."},
    "shape": {"type": "string", "enum": list(SHAPES)},
}


class ImageTools:
    """The tool a bot uses to make pictures, and what its owner can do with them."""

    # The picture comes before the bot's sentence about it, so that sentence is the answer.
    answers: frozenset[str] = frozenset()

    def __init__(
        self,
        images: ImageService,
        store: BotImageStore,
        *,
        stopping: Callable[[str], bool] = lambda _run_id: False,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.images = images
        self.store = store
        self.stopping = stopping
        self.clock = clock
        self.wall_clock = wall_clock
        self._jobs: dict[str, ImageJob] = {}
        self._lock = threading.Lock()

    def definitions(self, bot: BotConfig, run: BotRun) -> list[dict[str, Any]]:
        if not bot.images or self.images.installed() is None:
            return []
        properties = dict(_PROPERTIES)
        made = self.store.list(bot.id)[:OFFERED_IMAGES]
        if made:
            latest, *older = made
            # Whole, because a model copies what it sees here and changes only a few words.
            listed = f"The latest, {latest.id}, was made from: {latest.prompt!r}."
            if older:
                listed += " Older: " + "; ".join(
                    f"{image.id} ({_short(image.prompt)})" for image in older
                )
            properties = {
                "image_id": {
                    "type": "string",
                    "description": "Set this when your owner wants a picture you made to be "
                    "different, such as another color. In prompt, send its whole description "
                    f"again with that change written into it. {listed}",
                },
                **properties,
            }
        return [
            function_tool(
                MAKE_IMAGE,
                _MAKE,
                {"type": "object", "properties": properties, "required": ["prompt"]},
            )
        ]

    def check(self, bot: BotConfig, run: BotRun, call: dict[str, Any]) -> Optional[ToolCheck]:
        name, arguments = call_parts(call)
        if name != MAKE_IMAGE:
            return None
        if not bot.images:
            return ToolCheck("deny", "this bot may not make pictures")
        if not isinstance(arguments, dict):
            return ToolCheck("deny", "tool arguments must be a JSON object")
        return ToolCheck("allow")

    def execute(
        self, bot: BotConfig, run: BotRun, call: dict[str, Any], *, approved: bool = False
    ) -> ToolResult:
        _, arguments = call_parts(call)
        if self._is_cut_short(bot.id, arguments.get("prompt")):
            return ToolResult(
                "That is the start of an earlier description. Write the whole new description, "
                "with your owner's change in it, and call make_image again.",
                "error",
            )
        before = self.store.get(str(arguments.get("image_id") or "").strip())
        if before is not None and before.bot_id != bot.id:
            before = None
        shape = str(arguments.get("shape") or "").strip().lower()
        width, height = (
            (before.width, before.height)
            if before is not None and not shape
            # A small model may invent a shape. The picture matters more than its outline.
            else SHAPES.get(shape, SHAPES["square"])
        )
        request = ImageRequest(
            prompt=arguments.get("prompt"),
            width=width,
            height=height,
            seed=before.seed if before is not None else None,
        )
        started = self.clock()
        first_step: list[float] = []
        made = self._make(
            bot.id,
            run.id,
            request,
            principal=f"{BOT_PRINCIPAL_PREFIX}{bot.id}",
            stopping=lambda: self.stopping(run.id),
            on_step=lambda: first_step or first_step.append(self.clock()),
        )
        return ToolResult(
            f"The picture ({made.id}) is in the conversation now, and your owner can see it. You "
            "cannot. Say so in one short sentence. Do not describe details, repeat the "
            "description, or invent a link.",
            # Waiting for the model or for another picture is not the bot's doing.
            waited=max(0.0, first_step[0] - started) if first_step else 0.0,
        )

    def _is_cut_short(self, bot_id: str, prompt: Any) -> bool:
        """Small models repeat an earlier description up to an ellipsis and call it new."""
        if not isinstance(prompt, str) or not prompt.rstrip().endswith(("...", "…")):
            return False
        start = " ".join(prompt.split()).rstrip(".… ")
        return any(image.prompt.startswith(start) for image in self.store.list(bot_id))

    def again(self, payload: dict[str, Any]) -> BotImage:
        """Make a picture again for its owner, with whatever they changed."""
        before = self.store.get(_text(payload, "image_id"))
        if before is None:
            raise BotNotFound("picture was not found")
        size = payload.get("size")
        width, height = parse_size(size) if size else (before.width, before.height)
        # The same picture with a new description, or a new take on the same one.
        same = payload.get("keep_seed")
        if same is not None and not isinstance(same, bool):
            raise ValueError("keep_seed must be true or false")
        return self._make(
            before.bot_id,
            before.run_id,
            ImageRequest(
                prompt=payload.get("prompt") or before.prompt,
                width=width,
                height=height,
                seed=before.seed if same else None,
            ),
            principal=None,
            request_id=payload.get("request_id"),
        )

    def jobs(self, bot_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.items())
        return [
            {"id": number, **asdict(job)}
            for number, job in jobs
            if bot_id is None or job.bot_id == bot_id
        ]

    def forget(self, bot_id: str) -> None:
        """The bot was deleted, and its rows with it."""
        self.store.sweep()

    def _make(
        self,
        bot_id: str,
        run_id: Optional[str],
        request: ImageRequest,
        *,
        principal: Optional[str],
        request_id: Optional[str] = None,
        stopping: Callable[[], bool] = lambda: False,
        on_step: Callable[[], Any] = lambda: None,
    ) -> BotImage:
        request = request.checked(self.images.limits)
        model = self.images.choose(None)
        self.store.check_room(bot_id)
        if request_id is not None and not re.fullmatch(r"[\w-]{1,100}", str(request_id)):
            raise ValueError("request_id must be letters, digits, - or _")
        number = str(request_id or f"image-{secrets.token_hex(8)}")
        job = ImageJob(bot_id, run_id, request.prompt, request.width, request.height)

        def show(progress: ImageProgress) -> None:
            if progress.step:
                on_step()
            with self._lock:
                self._jobs[number] = ImageJob(
                    bot_id, run_id, job.prompt, job.width, job.height,
                    progress.step, progress.steps,
                )

        def work(cancel_event: threading.Event) -> list[MadeImage]:
            return self.images.make(
                request,
                tenant=principal,
                cancel_event=_Stop(cancel_event, stopping),
                on_progress=show,
            )

        try:
            made = self.images.runtime.run_operation(
                number, "image", model.name, work, principal_id=principal
            )
            return self.store.save(
                bot_id, run_id, request.prompt, made[0], now=self.wall_clock()
            )
        finally:
            with self._lock:
                self._jobs.pop(number, None)


class ImageEndpoints:
    """The bot routes for pictures. Everything that changes something needs POST."""

    def __init__(self, tools: ImageTools) -> None:
        self.tools = tools

    def list(self, bot_id: Optional[str]) -> dict[str, Any]:
        model = self.tools.images.installed()
        return {
            "images": [image.to_dict() for image in self.tools.store.list(bot_id)],
            "making": self.tools.jobs(bot_id),
            "model": model.name if model is not None else None,
        }

    def get(self, image_id: str) -> dict[str, Any]:
        png = self.tools.store.png(image_id)
        image = self.tools.store.get(image_id)
        if image is None:
            raise BotNotFound("picture was not found")
        return {"image": image.to_dict(), "png": base64.b64encode(png).decode("ascii")}

    def again(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"image": self.tools.again(payload).to_dict()}

    def delete(self, payload: dict[str, Any]) -> dict[str, Any]:
        image_id = _text(payload, "image_id")
        if not self.tools.store.delete(image_id):
            raise BotNotFound("picture was not found")
        return {"image_id": image_id, "removed": True}


def _short(prompt: str, limit: int = 60) -> str:
    # Whole words and no ellipsis, which models copy into the next description.
    return prompt if len(prompt) <= limit else prompt[:limit].rsplit(" ", 1)[0]


def _text(payload: dict[str, Any], name: str) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing required field: {name}")
    return value.strip()
