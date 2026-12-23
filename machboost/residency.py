"""Choose which idle models to unload when a new one needs room."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Any, Iterable, Optional, Protocol, Sequence

from .image_models import image_model_bytes
from .models import cached_repo_path, ollama_model_bytes


MAX_MODELS_ENV = "MACHBOOST_MAX_MODELS"
MEMORY_FRACTION_ENV = "MACHBOOST_MODEL_MEMORY_FRACTION"
DEFAULT_MAX_MODELS = 4
# Leaves room for the system, prompt caches, and the user's own applications.
DEFAULT_MEMORY_FRACTION = 0.75


@dataclass(frozen=True)
class Resident:
    """A loaded or loading model, as the policy sees it."""

    key: Any
    size_bytes: int
    last_used_at: float
    idle: bool


@dataclass(frozen=True)
class Placement:
    evict: tuple[Any, ...] = ()
    fits: bool = True


class ResidencyPolicy(Protocol):
    def size_of(self, repositories: Iterable[str]) -> int:
        """Estimate the memory a model's weights need."""

    def place(self, residents: Sequence[Resident], incoming_bytes: int) -> Placement:
        """Pick idle models to unload, and say whether the new one then fits."""


class MemoryAwareResidency:
    """Unload least-recently-used idle models to respect a count and memory cap."""

    def __init__(
        self,
        *,
        max_models: Optional[int] = None,
        memory_bytes: Optional[int] = None,
    ) -> None:
        self.max_models = int(
            os.environ.get(MAX_MODELS_ENV, DEFAULT_MAX_MODELS)
            if max_models is None
            else max_models
        )
        if self.max_models < 1:
            raise ValueError("the resident model limit must be at least 1")
        self.memory_bytes = _memory_budget() if memory_bytes is None else int(memory_bytes)

    def size_of(self, repositories: Iterable[str]) -> int:
        return sum(
            image_model_bytes(name)
            or _weight_bytes(cached_repo_path(name))
            or ollama_model_bytes(name)
            for name in repositories
        )

    def place(self, residents: Sequence[Resident], incoming_bytes: int) -> Placement:
        remaining = list(residents)
        evicted: list[Any] = []
        idle = sorted(
            (item for item in residents if item.idle), key=lambda item: item.last_used_at
        )
        while not self._fits(remaining, incoming_bytes) and idle:
            victim = idle.pop(0)
            remaining.remove(victim)
            evicted.append(victim.key)
        return Placement(tuple(evicted), self._fits(remaining, incoming_bytes))

    def _fits(self, residents: Sequence[Resident], incoming_bytes: int) -> bool:
        # A model larger than the budget may still be tried when it is alone.
        return not residents or (
            len(residents) < self.max_models
            and sum(item.size_bytes for item in residents) + incoming_bytes
            <= self.memory_bytes
        )


class PendingLoad:
    """One in-progress load that concurrent requests for the model share."""

    def __init__(self, size_bytes: int, started_at: float) -> None:
        self.size_bytes = size_bytes
        self.started_at = started_at
        self.done = threading.Event()
        self.error: Optional[BaseException] = None


def _weight_bytes(path: Optional[Path]) -> int:
    if path is None:
        return 0
    try:
        return sum(item.stat().st_size for item in path.glob("*.safetensors"))
    except OSError:
        return 0


def _memory_budget() -> int:
    fraction = float(os.environ.get(MEMORY_FRACTION_ENV, DEFAULT_MEMORY_FRACTION))
    if not 0 < fraction <= 1:
        raise ValueError(f"{MEMORY_FRACTION_ENV} must be above 0 and at most 1")
    return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") * fraction)
