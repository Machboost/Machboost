"""What a person sees and decides about the sandbox in the terminal."""

from __future__ import annotations

import sys
from typing import Callable, Optional, Sequence, TextIO

from .coding import FOR_PROJECT, ONCE, CodingWorkspace
from .sandbox import Blocked

USAGE = "usage: /sandbox on|off|forget"
HELP = "  /sandbox          show, turn on or off, or forget what this project may reach"


def sandbox_label(coding: CodingWorkspace) -> str:
    return "sandbox on" if coding.sandbox.active else "sandbox off"


def sandbox_command(coding: CodingWorkspace, setting: str, *, output: TextIO, error: TextIO) -> None:
    if setting not in {"", "on", "off", "forget"}:
        print(USAGE, file=error)
        return
    if setting == "on" and not coding.sandbox_available:
        print("This system has no sandbox MachBoost can use.", file=error)
        return
    if setting in {"on", "off"}:
        coding.use_sandbox(setting == "on")
    if setting == "forget":
        coding.sandbox.forget()
    print(f"Sandbox: {coding.sandbox.summary()}", file=output)
    for access in coding.sandbox.allowed():
        print(f"  allowed here: {access.title}", file=output)


def ask_about_blocked(
    blocked: Sequence[Blocked],
    *,
    input_func: Callable[[str], str] = input,
    output: Optional[TextIO] = None,
) -> Optional[str]:
    output = output or sys.stdout
    print("\nThe sandbox stopped this command from reaching:", file=output)
    for item in blocked:
        note = "" if item.allowable else " (only possible with /sandbox off)"
        print(f"  {item.text}{note}", file=output)
    try:
        answer = input_func("Allow this and run the command again? [o]nce, for this [p]roject, [N]o ")
    except (EOFError, KeyboardInterrupt):
        print("", file=output)
        return None
    return {"o": ONCE, "once": ONCE, "p": FOR_PROJECT, "project": FOR_PROJECT}.get(answer.strip().lower())
