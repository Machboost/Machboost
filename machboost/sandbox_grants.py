"""Remember what the person allowed for a project."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Optional

from .sandbox import KINDS, Access

FILE_NAME = "sandbox.json"
SCHEMA = "machboost.sandbox.v1"


def state_home() -> Path:
    return Path(os.environ.get("MACHBOOST_HOME", "~/.machboost")).expanduser()


class NoGrants:
    """For whoever must not benefit from what was allowed for someone else."""

    def list(self, project: str) -> list[Access]:
        return []

    def add(self, project: str, access: Access) -> None:
        raise ValueError("nothing can be allowed for good here")

    def clear(self, project: str) -> None:
        return None


class FileGrants:
    """Grants in one file of MachBoost's own folder, which no sandboxed command can reach."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or state_home() / FILE_NAME

    def list(self, project: str) -> list[Access]:
        rows = self._read().get(project, [])
        return [
            Access(row["kind"], row["target"])
            for row in rows
            if isinstance(row, dict) and row.get("kind") in KINDS and isinstance(row.get("target"), str)
            and row["target"]
        ]

    def add(self, project: str, access: Access) -> None:
        def change(projects: dict[str, Any]) -> None:
            rows = projects.setdefault(project, [])
            if access.to_dict() not in rows:
                rows.append(access.to_dict())

        self._change(change)

    def clear(self, project: str) -> None:
        self._change(lambda projects: projects.pop(project, None))

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        projects = data.get("projects") if isinstance(data, dict) else None
        return projects if isinstance(projects, dict) else {}

    def _change(self, change: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # The app and the command line may both be saving.
        with open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            projects = self._read()
            change(projects)
            handle, name = tempfile.mkstemp(dir=self.path.parent, prefix=f".{FILE_NAME}.")
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump({"schema": SCHEMA, "projects": projects}, stream, indent=2)
            os.replace(name, self.path)
