"""Makes images with a resident image model, and makes room for it first."""

from __future__ import annotations

from dataclasses import dataclass
import re
import secrets
import subprocess
import threading
import time
from typing import Any, Callable, Optional, Protocol

from .image_engine import MAX_SEED, ImageLimits, ImageRequest
from .image_models import (
    GIGABYTE,
    IMAGE_BACKEND,
    IMAGE_MODELS,
    ImageModel,
    find_image_model,
    image_model_path,
    image_runtime_available,
    installed_image_model,
)
from .image_rules import ImageRules, WordRules, check
from .scheduler import RequestAdmissionError

# Short, because the memory is worth more to a chat than a faster second picture.
KEEP_ALIVE_SECONDS = 60.0
# Kept free for the system and everything else that is running.
SPARE_BYTES = 2 * GIGABYTE
SETTLE_SECONDS = 2.0
SETTLE_POLL_SECONDS = 0.2
VM_STAT = "/usr/bin/vm_stat"
NOT_INSTALLED = "No image model is installed. Download one in Models, or with `machboost pull {name}`."


class ImageModelMissing(ValueError):
    code = "image_model_missing"


class MemoryProbe(Protocol):
    def __call__(self) -> Optional[int]:
        """Bytes a program can use without pushing others into swap, if known."""


def free_memory_bytes() -> Optional[int]:
    """Memory that is unused or only holds files that can be read again."""
    try:
        text = subprocess.run(
            [VM_STAT], capture_output=True, text=True, timeout=5, check=True
        ).stdout
        size = int(re.search(r"page size of (\d+) bytes", text)[1])
        pages = {name: int(count) for name, count in re.findall(r"^(.+?):\s+(\d+)\.$", text, re.M)}
        reusable = ("Pages free", "Pages speculative", "File-backed pages", "Pages purgeable")
        return size * sum(pages[name] for name in reusable)
    except (OSError, subprocess.SubprocessError, TypeError, KeyError):
        return None


@dataclass(frozen=True)
class MadeImage:
    png: bytes
    seed: int
    width: int
    height: int
    steps: int
    model: str
    seconds: float


@dataclass(frozen=True)
class ImageProgress:
    """How far a request is: picture `index` of `count`, step `step` of `steps`."""

    index: int
    count: int
    step: int
    steps: int


class ImageService:
    def __init__(
        self,
        runtime: Any,
        *,
        rules: ImageRules = WordRules(),
        limits: ImageLimits = ImageLimits(),
        memory: MemoryProbe = free_memory_bytes,
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[float], None] = time.sleep,
    ) -> None:
        self.runtime = runtime
        self.rules = rules
        self.limits = limits
        self.memory = memory
        self.clock = clock
        self.wait = wait

    def installed(self) -> Optional[ImageModel]:
        return installed_image_model()

    def choose(self, name: Optional[str]) -> ImageModel:
        """The named model, or the installed one. Raises when it cannot be used."""
        model = find_image_model(name) if name else installed_image_model()
        if name and model is None:
            raise ImageModelMissing(f"{name} is not a model that makes images")
        if model is None or image_model_path(model) is None:
            wanted = model or next(iter(IMAGE_MODELS.values()))
            raise ImageModelMissing(NOT_INSTALLED.format(name=wanted.name))
        if not image_runtime_available():
            raise ImageModelMissing("This copy of MachBoost cannot make images")
        return model

    def make(
        self,
        request: ImageRequest,
        *,
        model: Optional[str] = None,
        tenant: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Callable[[ImageProgress], None] = lambda _: None,
        on_image: Callable[[int, MadeImage], None] = lambda _index, _image: None,
    ) -> list[MadeImage]:
        """Make every picture asked for. `on_image` gets each one as it finishes."""
        request = request.checked(self.limits)
        check(request.prompt, self.rules)
        chosen = self.choose(model)
        cancel_event = cancel_event or threading.Event()
        steps = request.steps or chosen.steps
        seed = secrets.randbelow(MAX_SEED) if request.seed is None else request.seed
        made: list[MadeImage] = []
        on_progress(ImageProgress(0, request.count, 0, steps))
        unloaded = self._make_room(chosen)
        entry = None
        try:
            entry, _ = self.runtime.get_or_load(
                chosen.name,
                keep_alive=KEEP_ALIVE_SECONDS,
                cancel_event=cancel_event,
                for_images=True,
            )
            with entry.scheduler.slot(tenant_key=tenant, cancel_event=cancel_event) as lease:
                for index in range(request.count):
                    started = self.clock()
                    picture_seed = (seed + index) % (MAX_SEED + 1)

                    def on_step(step: int, index: int = index) -> None:
                        entry.last_used_at = self.runtime.clock()
                        on_progress(ImageProgress(index, request.count, step, steps))

                    png = lease.resource.make(
                        request.prompt,
                        width=request.width,
                        height=request.height,
                        steps=steps,
                        seed=picture_seed,
                        on_step=on_step,
                        cancel_event=cancel_event,
                    )
                    image = MadeImage(
                        png, picture_seed, request.width, request.height, steps, chosen.name,
                        round(self.clock() - started, 1),
                    )
                    made.append(image)
                    on_image(index, image)
            entry.last_used_at = self.runtime.clock()
        finally:
            # Memory taken from another model goes back to it, because it is likely needed
            # next. A process that failed or was ended holds nothing worth keeping.
            if unloaded or (entry is not None and not entry.accelerator.alive):
                self.runtime.stop(chosen.name, timeout=SETTLE_SECONDS)
        return made

    def _make_room(self, model: ImageModel) -> int:
        """Unload idle models until the image model fits. Returns how many were."""
        if any(row["backend"] == IMAGE_BACKEND for row in self.runtime.ps()):
            return 0
        needed = model.working_bytes + SPARE_BYTES
        unloaded = 0
        while (free := self._settled_memory(needed, wait=unloaded > 0)) is not None:
            if free >= needed:
                break
            if not self.runtime.unload_idle():
                raise RequestAdmissionError(
                    f"Making an image needs {needed / GIGABYTE:.0f} GB of free memory, and this Mac "
                    f"has {free / GIGABYTE:.0f} GB. Close some apps or unload a model, then try again.",
                    reason="not_enough_memory",
                )
            unloaded += 1
        return unloaded

    def _settled_memory(self, needed: int, *, wait: bool) -> Optional[int]:
        """Read free memory, giving the system a moment to take back an unloaded model."""
        deadline = self.clock() + SETTLE_SECONDS
        free = self.memory()
        while wait and free is not None and free < needed and self.clock() < deadline:
            self.wait(SETTLE_POLL_SECONDS)
            free = self.memory()
        return free
