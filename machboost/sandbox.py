"""Confine the commands an AI runs, whatever it was told or tricked into running.

A sandbox decides what a command can reach before it starts. The operating system then
enforces that for the command and everything it starts. Whatever was refused comes back
as `Blocked`, so a person can allow that one thing. Nothing a model says reaches these
calls: only the person's own answer does.
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
from typing import Collection, Iterable, Mapping, Optional, Protocol, Sequence

READ, WRITE, SITE, PORT, VARIABLE = "read", "write", "site", "port", "variable"
# Starting other apps and services, which macOS would run outside the sandbox.
PROGRAM = "program"
KINDS = (READ, WRITE, SITE, PORT, VARIABLE)


@dataclass(frozen=True)
class Access:
    """One thing a command may reach: a path, a site, a local port, or a variable."""

    kind: str
    target: str

    def __post_init__(self) -> None:
        if self.kind not in (*KINDS, PROGRAM) or not self.target:
            raise ValueError(f"unknown kind of access: {self.kind}")

    @property
    def title(self) -> str:
        target = shown_path(self.target) if self.kind in (READ, WRITE) else self.target
        # A file name must not be able to disguise the question it appears in.
        target = "".join(
            character if character.isprintable() else character.encode("unicode_escape").decode("ascii")
            for character in target
        )
        return {
            READ: f"read {target}",
            WRITE: f"change {target}",
            SITE: f"connect to {target}",
            PORT: f"connect to port {target} on this Mac",
            VARIABLE: f"see the variable {target}",
            PROGRAM: f"use {target}",
        }[self.kind]

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "target": self.target}


@dataclass(frozen=True)
class Blocked:
    """Something a command tried and was refused."""

    access: Access
    reason: str
    # Some things can only be had by running without the sandbox.
    allowable: bool = True

    @property
    def text(self) -> str:
        return f"{self.access.title}: {self.reason}"


@dataclass(frozen=True)
class Launch:
    arguments: Sequence[str]
    environment: Mapping[str, str]


class SandboxError(RuntimeError):
    """The sandbox cannot be set up, so the command must not run."""


class Sandbox(Protocol):
    # Whether commands are confined at all.
    active: bool

    def launch(self, shell: str, command: str, *, sessions: Collection[int] = ()) -> Launch:
        """How to start a command. `sessions` are those of commands that already run."""

    def blocked(self, output: str) -> list[Blocked]:
        """What was refused since the last launch. Called when a command has failed."""

    def allow(self, access: Access, *, for_project: bool) -> None:
        """Open one thing for the next command only, or for this project from now on."""

    def allowed(self) -> list[Access]: ...

    def forget(self) -> None:
        """Take back everything allowed for this project."""

    def summary(self) -> str: ...

    def close(self) -> None: ...


# Set for MachBoost itself and not meant for the commands it runs.
PRIVATE_VARIABLES = (
    "MACHBOOST_API_TOKEN", "MACHBOOST_API_KEY", "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED",
)


class Unconfined:
    """No sandbox: commands can do whatever the person's account can."""

    active = False

    def launch(self, shell: str, command: str, *, sessions: Collection[int] = ()) -> Launch:
        environment = {
            name: value for name, value in os.environ.items() if name not in PRIVATE_VARIABLES
        }
        return Launch([shell, "-lc", command], environment)

    def blocked(self, output: str) -> list[Blocked]:
        return []

    def allow(self, access: Access, *, for_project: bool) -> None:
        raise SandboxError("commands already run without the sandbox")

    def allowed(self) -> list[Access]:
        return []

    def forget(self) -> None:
        return None

    def summary(self) -> str:
        return "Off. Commands can reach everything your account can."

    def close(self) -> None:
        return None


class ProjectGrants(Protocol):
    """What the person allowed for a project. Kept where no command can write."""

    def list(self, project: str) -> list[Access]: ...

    def add(self, project: str, access: Access) -> None: ...

    def clear(self, project: str) -> None: ...


def explain(blocked: Iterable[Blocked]) -> str:
    """Tell the model what was refused, so that it works around it instead of guessing."""
    items = list(blocked)
    if not items:
        return ""
    lines = [f"- {item.text}" for item in items]
    rule = (
        "Only the user can allow this. Do not try to get around it: use another way, or say what "
        "is needed and why."
    )
    return "[Blocked by the sandbox]\n" + "\n".join(lines) + f"\n{rule}"


def shown_path(path: str) -> str:
    home = str(Path.home())
    return "~" + path[len(home):] if path == home or path.startswith(home + os.sep) else path


def real_path(path: Path | str) -> Path:
    """The path as the kernel spells it, which is what a sandbox compares with.

    Links, letter case, and the form of accented letters can all differ from what was typed.
    """
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        name = fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024))
        return Path(os.fsdecode(name.split(b"\0", 1)[0]))
    finally:
        os.close(descriptor)


def project_sandbox(
    root: Path, *, own_ports: Iterable[int] = (), grants: Optional[ProjectGrants] = None
) -> Sandbox:
    """The sandbox for commands in one project, or none where the system has none."""
    from .sandbox_grants import FileGrants
    from .sandbox_seatbelt import Seatbelt

    if not Seatbelt.available():
        return Unconfined()
    return Seatbelt(root, own_ports=own_ports, grants=grants or FileGrants())
