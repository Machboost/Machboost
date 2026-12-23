"""Small draft models that speed up a larger one.

The entries are data: a draft model is used only after someone downloaded it, and
only while it is measurably faster on this Mac. Adding a pair means adding a row
to the file, plus a loader when its ``model_type`` is new.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Optional, Protocol

CATALOG_FILE = Path(__file__).with_name("draft_catalog.json")


@dataclass(frozen=True)
class DraftPair:
    repository: str
    # Lowercase patterns of the repositories this draft model was made for.
    targets: tuple[str, ...]
    model_type: str
    download_size_gb: float
    license: str

    def fits(self, model: str) -> bool:
        return any(fnmatchcase(model.lower(), pattern) for pattern in self.targets)


class DraftCatalog(Protocol):
    def pairs(self) -> list[DraftPair]: ...


class FileDraftCatalog:
    def __init__(self, path: Path = CATALOG_FILE) -> None:
        self.path = path

    def pairs(self) -> list[DraftPair]:
        rows = json.loads(self.path.read_text(encoding="utf-8"))["draft_models"]
        return [
            DraftPair(
                **{
                    **{key: value for key, value in row.items() if key != "source"},
                    "targets": tuple(row["targets"]),
                }
            )
            for row in rows
        ]


def draft_pair_for(model: str, catalog: Optional[DraftCatalog] = None) -> Optional[DraftPair]:
    """Return the draft model made for a model, whether or not it is downloaded."""
    pairs = catalog.pairs() if catalog is not None else _shipped_pairs()
    return next((pair for pair in pairs if pair.fits(model)), None)


def draft_pair_named(repository: str) -> Optional[DraftPair]:
    """Return the pair whose draft model this repository is."""
    wanted = repository.strip().lower()
    return next(
        (pair for pair in _shipped_pairs() if pair.repository.lower() == wanted), None
    )


@lru_cache(maxsize=1)
def _shipped_pairs() -> tuple[DraftPair, ...]:
    return tuple(FileDraftCatalog().pairs())
