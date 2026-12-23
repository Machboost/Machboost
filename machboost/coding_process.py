"""Run repository commands so that none of them outlives MachBoost."""

from __future__ import annotations

from dataclasses import dataclass
import os
import signal
import subprocess
import threading
import time
from typing import Callable, Optional, Protocol, Sequence

from .sandbox import Blocked, Sandbox, SandboxError, Unconfined

SHELL = "/bin/zsh"
POLL_SECONDS = 0.05
# Time for output to arrive after a command ends.
DRAIN_SECONDS = 0.5
# A server that cannot start usually says so within this time.
STARTUP_SECONDS = 2.0
STOP_SECONDS = 3.0
MAX_BACKGROUND = 8
MAX_BUFFERED_CHARS = 200_000
READ_BYTES = 64 * 1024
# Reads "+ group" and "- group" lines. Its input closes when MachBoost ends for any
# reason, a crash included, and then it stops every group that is still listed.
GUARD_SCRIPT = """
groups=" "
while read -r action group; do
  case "$action" in
    +) groups="$groups$group " ;;
    -) groups="${groups%% $group *} ${groups#* $group }" ;;
  esac
done
for group in $groups; do kill -KILL -- "-$group" 2>/dev/null; done
"""

# How programs report what the system refused, in any letter case.
REFUSED = "peration not permitted"

OutputListener = Callable[[str], None]


@dataclass(frozen=True)
class CommandResult:
    output: str
    # None while the command is still running.
    exit_code: Optional[int]
    process_id: Optional[str] = None
    timed_out: bool = False
    cancelled: bool = False
    # What the sandbox refused, when the command failed.
    blocked: tuple[Blocked, ...] = ()


class CommandRunner(Protocol):
    sandbox: Sandbox

    def run(
        self,
        command: str,
        *,
        timeout: float,
        background: bool = False,
        cancel: Optional[threading.Event] = None,
        on_output: Optional[OutputListener] = None,
    ) -> CommandResult: ...

    def read(
        self, process_id: str, *, wait: float = 0, cancel: Optional[threading.Event] = None
    ) -> CommandResult: ...

    def stop(self, process_id: str) -> CommandResult: ...

    def news(self) -> list[tuple[str, CommandResult]]: ...

    def running(self) -> list[tuple[str, str]]: ...

    def close(self) -> None: ...


class _Running:
    def __init__(self, command: str, process: subprocess.Popen[bytes]) -> None:
        self.command = command
        self.process = process
        self.on_output: Optional[OutputListener] = None
        self._lock = threading.Lock()
        self._unread = ""
        self._dropped = 0
        self.finished = threading.Event()
        threading.Thread(target=self._collect, daemon=True).start()

    def _collect(self) -> None:
        assert self.process.stdout is not None
        descriptor = self.process.stdout.fileno()
        try:
            while data := os.read(descriptor, READ_BYTES):
                text = data.decode("utf-8", errors="replace")
                with self._lock:
                    self._unread += text
                    extra = len(self._unread) - MAX_BUFFERED_CHARS
                    if extra > 0:
                        half = MAX_BUFFERED_CHARS // 2
                        self._unread = self._unread[:half] + self._unread[half + extra :]
                        self._dropped += extra
                    listener = self.on_output
                if listener is not None:
                    listener(text)
        except OSError:
            pass
        finally:
            self.process.stdout.close()
            self.finished.set()

    def take(self) -> str:
        with self._lock:
            text, dropped = self._unread, self._dropped
            self._unread, self._dropped = "", 0
        if dropped:
            half = MAX_BUFFERED_CHARS // 2
            text = f"{text[:half]}\n... {dropped} characters dropped ...\n{text[half:]}"
        return text

    def alive(self) -> bool:
        """Whether anything the command started is left, even after its shell ended."""
        self.process.poll()
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # macOS reports a group that only holds an ended process this way.
            return self.process.returncode is None
        return True

    def kill(self, sign: int) -> None:
        try:
            os.killpg(self.process.pid, sign)
        except (ProcessLookupError, PermissionError):
            pass


class ProcessRunner:
    """Run commands in their own process groups, in the foreground or the background."""

    def __init__(self, root: os.PathLike[str] | str, *, sandbox: Optional[Sandbox] = None) -> None:
        self.root = str(root)
        self.sandbox: Sandbox = sandbox or Unconfined()
        self._background: dict[str, _Running] = {}
        self._foreground: set[_Running] = set()
        self._lock = threading.Lock()
        self._started = 0
        self._guard: Optional[subprocess.Popen[str]] = None
        self._closed = False

    def run(
        self,
        command: str,
        *,
        timeout: float,
        background: bool = False,
        cancel: Optional[threading.Event] = None,
        on_output: Optional[OutputListener] = None,
    ) -> CommandResult:
        if background and len(self.running()) >= MAX_BACKGROUND:
            raise ValueError(f"{MAX_BACKGROUND} commands already run in the background; stop one first")
        running = self._start(command, on_output)
        limit = STARTUP_SECONDS if background else timeout
        deadline = time.monotonic() + limit
        try:
            while running.process.poll() is None and time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    self._end(running)
                    return CommandResult(running.take(), None, cancelled=True)
                time.sleep(POLL_SECONDS)
        except BaseException:
            self._end(running)
            raise
        code = running.process.returncode
        if code is None and not background:
            self._end(running)
            output = running.take()
            return CommandResult(output, None, timed_out=True, blocked=self._blocked(output))
        if code is not None:
            running.finished.wait(DRAIN_SECONDS)
        if running.alive():
            # Either asked for, or left behind by something like "server &".
            return CommandResult(running.take(), code, process_id=self._keep(running))
        self._forget(running)
        output = running.take()
        return CommandResult(output, code, blocked=self._blocked(output) if code or REFUSED in output else ())

    def _blocked(self, output: str) -> tuple[Blocked, ...]:
        return tuple(self.sandbox.blocked(output))

    def read(
        self, process_id: str, *, wait: float = 0, cancel: Optional[threading.Event] = None
    ) -> CommandResult:
        running = self._find(process_id)
        deadline = time.monotonic() + wait
        output = running.take()
        while not output and running.alive() and time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                break
            time.sleep(POLL_SECONDS)
            output = running.take()
        if running.alive():
            return CommandResult(output, None, process_id=process_id)
        running.finished.wait(DRAIN_SECONDS)
        output += running.take()
        self._drop(process_id)
        return CommandResult(output, running.process.returncode)

    def stop(self, process_id: str) -> CommandResult:
        running = self._find(process_id)
        running.kill(signal.SIGTERM)
        deadline = time.monotonic() + STOP_SECONDS
        while running.alive() and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
        self._end(running)
        self._drop(process_id)
        return CommandResult(running.take(), running.process.returncode)

    def news(self) -> list[tuple[str, CommandResult]]:
        """What background commands printed since anyone looked, and which have ended."""
        with self._lock:
            known = list(self._background)
        results = [(process_id, self.read(process_id)) for process_id in known]
        return [(process_id, item) for process_id, item in results if item.output or not item.process_id]

    def running(self) -> list[tuple[str, str]]:
        with self._lock:
            items = list(self._background.items())
        return [(process_id, item.command) for process_id, item in items if item.alive()]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            left = [*self._background.values(), *self._foreground]
            self._background.clear()
            guard, self._guard = self._guard, None
        for running in left:
            running.kill(signal.SIGKILL)
        if guard is not None and guard.stdin is not None:
            guard.stdin.close()
            guard.wait()

    def _start(self, command: str, on_output: Optional[OutputListener]) -> _Running:
        with self._lock:
            sessions = [item.process.pid for item in (*self._background.values(), *self._foreground)]
        try:
            launch = self.sandbox.launch(SHELL, command, sessions=sessions)
        except (OSError, subprocess.SubprocessError) as exc:
            # Never run it unprotected instead.
            raise SandboxError(f"The sandbox could not start: {exc}") from exc
        with self._lock:
            if self._closed:
                raise RuntimeError("the coding session has ended")
            self._ensure_guard()
            try:
                process = subprocess.Popen(
                    launch.arguments,
                    cwd=self.root,
                    env=launch.environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as exc:
                raise RuntimeError(f"Unable to start command: {exc}") from exc
            self._tell_guard("+", process.pid)
            running = _Running(command, process)
            running.on_output = on_output
            self._foreground.add(running)
        return running

    def _ensure_guard(self) -> None:
        if self._guard is not None and self._guard.poll() is None:
            return
        self._guard = subprocess.Popen(
            ["/bin/sh", "-c", GUARD_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            # Ctrl-C in the terminal must not stop the guard first.
            start_new_session=True,
        )
        for running in (*self._background.values(), *self._foreground):
            self._tell_guard("+", running.process.pid)

    def _tell_guard(self, action: str, group: int) -> None:
        guard = self._guard
        if guard is None or guard.stdin is None:
            return
        try:
            guard.stdin.write(f"{action} {group}\n")
            guard.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass

    def _keep(self, running: _Running) -> str:
        with self._lock:
            self._started += 1
            process_id = f"bg{self._started}"
            running.on_output = None
            self._foreground.discard(running)
            self._background[process_id] = running
        return process_id

    def _find(self, process_id: str) -> _Running:
        with self._lock:
            running = self._background.get(process_id)
            known = ", ".join(self._background) or "none"
        if running is None:
            raise ValueError(f"no background command {process_id!r}; running: {known}")
        return running

    def _drop(self, process_id: str) -> None:
        with self._lock:
            running = self._background.pop(process_id, None)
        if running is not None:
            self._forget(running)

    def _end(self, running: _Running) -> None:
        running.kill(signal.SIGKILL)
        running.process.wait()
        running.finished.wait(DRAIN_SECONDS)
        self._forget(running)

    def _forget(self, running: _Running) -> None:
        with self._lock:
            self._foreground.discard(running)
            self._tell_guard("-", running.process.pid)


def describe_running(items: Sequence[tuple[str, str]]) -> str:
    return "\n".join(f"{process_id}: {command}" for process_id, command in items)
