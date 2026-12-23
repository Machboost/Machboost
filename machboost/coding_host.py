"""Offer the coding tools to another program over standard input and output.

    python -m machboost.coding_host --root /path/to/repository

Each line is one JSON object. Requests carry an "id" and a "method":

    open                        tools with their effects, and the prompt text
    prepare  {call}             what a call would do, and a token that stands for it
    run      {call, token}      do it; "output" events may come before the result
    cancel   {target}           stop the request with that id
    jobs                        commands still running in the background
    sandbox  {active, forget}   whether commands are confined, and what the person allowed
    allow    {access, scope}    the person's answer about something the sandbox refused

The host never decides whether a call may run. It reports the effect, and it refuses to
run anything but a plain read without the token of exactly what was prepared. It opens no
network port, and it ends, with everything it started, when its input closes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import threading
from typing import Any, BinaryIO, Optional, Sequence

from .coding import FOR_PROJECT, ONCE, READ, CodingWorkspace, Prepared, coding_prompt, project_guidance
from .coding_tools import TOOLS
from .sandbox import Access

PROTOCOL = 1
MAX_REQUEST_BYTES = 16 * 1024 * 1024


class CodingHost:
    def __init__(self, workspace: CodingWorkspace, output: BinaryIO) -> None:
        self.workspace = workspace
        self._output = output
        self._writing = threading.Lock()
        self._running: dict[Any, threading.Event] = {}
        self._lock = threading.Lock()
        # Calls run one after another, as an agent makes them.
        self._turn = threading.Lock()

    def serve(self, lines: BinaryIO) -> None:
        try:
            while line := lines.readline(MAX_REQUEST_BYTES + 1):
                if len(line) > MAX_REQUEST_BYTES:
                    self._send({"id": None, "error": "request is too large"})
                    return
                if line.strip():
                    self._receive(line)
        finally:
            self.close()

    def close(self) -> None:
        with self._lock:
            for event in self._running.values():
                event.set()
        self.workspace.close()

    def _receive(self, line: bytes) -> None:
        request_id: Any = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params") or {}
            if method == "cancel":
                # Handled here, because the request to stop is what keeps the worker busy.
                with self._lock:
                    event = self._running.get(params.get("target"))
                if event is not None:
                    event.set()
                self._send({"id": request_id, "result": {"stopped": event is not None}})
                return
            handler = {
                "open": self._open, "prepare": self._prepare, "run": self._run, "jobs": self._jobs,
                "sandbox": self._sandbox, "allow": self._allow,
            }.get(method)
            if handler is None:
                raise ValueError(f"unknown method: {method}")
            cancel = threading.Event()
            with self._lock:
                self._running[request_id] = cancel
        except Exception as exc:
            self._send({"id": request_id, "error": f"{type(exc).__name__}: {exc}"})
            return

        def work() -> None:
            try:
                with self._turn:
                    reply = {"id": request_id, "result": handler(request_id, params, cancel)}
            except Exception as exc:
                reply = {"id": request_id, "error": f"{type(exc).__name__}: {exc}"}
            with self._lock:
                self._running.pop(request_id, None)
            self._send(reply)

        threading.Thread(target=work, daemon=True).start()

    def _open(self, _id: Any, _params: dict[str, Any], _cancel: threading.Event) -> dict[str, Any]:
        guidance, sources = project_guidance(self.workspace.root)
        return {
            "protocol": PROTOCOL,
            "root": str(self.workspace.root),
            "tools": [
                {"effect": tool.effect, "repeatable": tool.repeatable, "definition": tool.definition()}
                for tool in TOOLS
                if tool.offered
            ],
            "prompt": coding_prompt("{policy}", guidance, sandboxed=self.workspace.sandbox.active),
            "guidance": sources,
            "sandbox": self._status(),
        }

    def _prepare(self, _id: Any, params: dict[str, Any], _cancel: threading.Event) -> dict[str, Any]:
        return self._summary(self.workspace.prepare(params["call"]))

    def _run(self, request_id: Any, params: dict[str, Any], cancel: threading.Event) -> dict[str, Any]:
        prepared = self.workspace.prepare(params["call"])
        plain_read = prepared.effect == READ and not prepared.sensitive
        if not prepared.error and not plain_read and params.get("token") != prepared.token:
            # Without this, a file that changed after the approval would be edited unseen.
            return {
                "status": "error", "name": prepared.name, "changes": [],
                "content": "This is not what was approved. The file may have changed; read it again.",
            }
        if cancel.is_set():
            return {"status": "error", "name": prepared.name, "changes": [], "content": "Stopped by the user."}
        execution = self.workspace.run(
            prepared,
            cancel=cancel,
            on_output=lambda text: self._send({"id": request_id, "event": "output", "text": text}),
        )
        return {
            "status": execution.status,
            "name": execution.name,
            "content": execution.content,
            "changes": [
                {"path": change.path, "patch": change.patch()} for change in execution.changes
            ],
            "blocked": [
                {
                    **item.access.to_dict(), "title": item.access.title, "reason": item.reason,
                    "allowable": item.allowable,
                }
                for item in execution.blocked
            ],
        }

    def _jobs(self, _id: Any, _params: dict[str, Any], _cancel: threading.Event) -> dict[str, Any]:
        return {
            "jobs": [
                {"id": job_id, "command": command}
                for job_id, command in self.workspace.runner.running()
            ]
        }

    def _sandbox(self, _id: Any, params: dict[str, Any], _cancel: threading.Event) -> dict[str, Any]:
        if isinstance(params.get("active"), bool):
            self.workspace.use_sandbox(params["active"])
        if params.get("forget") is True:
            self.workspace.sandbox.forget()
        return self._status()

    def _allow(self, _id: Any, params: dict[str, Any], _cancel: threading.Event) -> dict[str, Any]:
        access = Access(str(params["access"]["kind"]), str(params["access"]["target"]))
        if params.get("scope") not in {ONCE, FOR_PROJECT}:
            raise ValueError("scope must be once or project")
        self.workspace.sandbox.allow(access, for_project=params["scope"] == FOR_PROJECT)
        return self._status()

    def _status(self) -> dict[str, Any]:
        sandbox = self.workspace.sandbox
        return {
            "active": sandbox.active,
            "available": self.workspace.sandbox_available,
            "summary": sandbox.summary(),
            "allowed": [item.title for item in sandbox.allowed()],
        }

    @staticmethod
    def _summary(prepared: Prepared) -> dict[str, Any]:
        return {
            "name": prepared.name,
            "effect": prepared.effect,
            "sensitive": prepared.sensitive,
            "title": prepared.title,
            "description": prepared.description,
            "token": prepared.token,
            "error": prepared.error or None,
        }

    def _send(self, message: dict[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=True).encode("ascii") + b"\n"
        with self._writing:
            try:
                self._output.write(line)
                self._output.flush()
            except (BrokenPipeError, ValueError):
                # The other program is gone, and its input will close too.
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Serve MachBoost's coding tools over stdio.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--no-sandbox", action="store_true", help="Run commands without the sandbox.")
    args = parser.parse_args(argv)
    # Anything printed by accident must not end up between the messages.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        # The program decides on every call, so no mode of our own may refuse one.
        workspace = CodingWorkspace(args.root, permission_mode="bypass")
        workspace.use_sandbox(not args.no_sandbox)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    host = CodingHost(workspace, output)

    def end(_signal: int, _frame: Any) -> None:
        host.close()
        os._exit(0)

    signal.signal(signal.SIGTERM, end)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    host.serve(sys.stdin.buffer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
