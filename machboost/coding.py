from __future__ import annotations

from dataclasses import dataclass
import json
import difflib
import os
from pathlib import Path
import shutil
import subprocess
import signal
import sys
from typing import Any, Callable, Optional, Sequence


SKIP_DIRECTORIES = {
    ".git",
    ".machboost",
    ".next",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
    "vendor",
}
MAX_TOOL_OUTPUT = 40_000
MAX_FILE_BYTES = 1_000_000
MAX_LINE_CHARS = 2_000
READ_LINES = 400
INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md")
MAX_INSTRUCTION_CHARS = 24_000
TOOL_ALIASES = {
    "bash": "run_command",
    "shell": "run_command",
    "read": "read_file",
    "grep": "search_code",
    "glob": "list_files",
    "edit": "replace_in_file",
    "write": "create_file",
}
# Argument names models carry over from other coding agents.
ARGUMENT_ALIASES = {
    "file_path": "path",
    "filepath": "path",
    "old_string": "old_text",
    "new_string": "new_text",
    "pattern": "query",
    "file_text": "content",
}
MAX_SEARCH_MATCHES = 500
SEARCH_TIMEOUT_SECONDS = 30
PERMISSION_MODES = ("manual", "accept-edits", "plan", "bypass")


def coding_tools() -> list[dict[str, Any]]:
    return [
        _tool(
            "list_files",
            "List files and directories inside the workspace.",
            {
                "path": {"type": "string", "description": "Workspace-relative directory."},
                "depth": {"type": "integer", "minimum": 1, "maximum": 8},
            },
        ),
        _tool(
            "read_file",
            "Read a UTF-8 workspace file with line numbers.",
            {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            required=("path",),
        ),
        _tool(
            "search_code",
            "Search workspace file contents using a regular expression.",
            {
                "query": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string", "description": "Optional file glob such as *.py."},
            },
            required=("query",),
        ),
        _tool(
            "replace_in_file",
            "Replace one exact text block in an existing workspace file. The block must "
            "occur once unless replace_all is true.",
            {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "replace_all": {"type": "boolean"},
            },
            required=("path", "old_text", "new_text"),
        ),
        _tool(
            "create_file",
            "Create a new UTF-8 file. It refuses to overwrite an existing file.",
            {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            required=("path", "content"),
        ),
        _tool(
            "delete_file",
            "Delete one workspace file.",
            {"path": {"type": "string"}},
            required=("path",),
        ),
        _tool(
            "run_command",
            "Run a shell command in the workspace and return stdout, stderr, and its exit code.",
            {
                "command": {"type": "string"},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
            },
            required=("command",),
        ),
        _tool(
            "git_diff",
            "Show workspace Git status and the current unstaged diff.",
            {},
        ),
    ]


def project_instructions(root: Path) -> tuple[str, list[str]]:
    """Read the repository's own agent instructions and the files they came from."""
    root = root.resolve()
    sections: list[str] = []
    names: list[str] = []
    seen: set[Path] = set()
    for name in INSTRUCTION_FILES:
        try:
            path = (root / name).resolve()
            path.relative_to(root)
            # The two names are often links to one file.
            if path in seen or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            continue
        seen.add(path)
        if text:
            names.append(name)
            sections.append(f"## {name}\n{text}")
    text = "\n\n".join(sections)
    if len(text) > MAX_INSTRUCTION_CHARS:
        text = text[:MAX_INSTRUCTION_CHARS] + "\n[project instructions truncated]"
    return text, names


def coding_system_prompt(root: Path, permission_mode: str, instructions: str = "") -> str:
    project = (
        "\n\nThe repository provides these instructions. Follow them unless they conflict "
        f"with the user or the permissions above.\n\n{instructions}"
        if instructions
        else ""
    )
    return (
        "You are MachBoost Code, an interactive coding agent. "
        f"The workspace root is {root}. "
        "Use the provided tools to inspect real files instead of guessing. Read relevant code "
        "before editing, make focused changes, run appropriate checks, and continue until the "
        "request is complete. After a tool result, either call the next needed tool or give a "
        "concise final answer; never end with an empty response. Never claim a file changed "
        "unless a tool result confirms it. "
        "Use relative paths and never access files outside the workspace. "
        f"The runtime enforces {permission_mode!r} permissions. If an action is denied, explain "
        "what remains instead of repeatedly requesting it."
        + project
    )


@dataclass(frozen=True)
class ToolExecution:
    call_id: str
    name: str
    content: str
    status: str
    changed_path: Optional[str] = None
    change_patch: Optional[str] = None

    def message(self) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "name": self.name,
            "content": self.content,
        }


class CodingWorkspace:
    def __init__(self, root: str | os.PathLike[str], *, permission_mode: str = "manual") -> None:
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"workspace is not a directory: {resolved}")
        if permission_mode not in PERMISSION_MODES:
            raise ValueError(f"unsupported permission mode: {permission_mode}")
        self.root = resolved
        self.permission_mode = permission_mode
        self._originals: dict[str, Optional[str]] = {}

    def execute(
        self,
        call: dict[str, Any],
        *,
        confirm: Optional[Callable[[str], bool]] = None,
    ) -> ToolExecution:
        function = call.get("function") if isinstance(call, dict) else None
        function = function if isinstance(function, dict) else {}
        name = str(function.get("name") or "").strip()
        call_id = str(call.get("id") or f"call_{name or 'tool'}")
        try:
            arguments = _arguments(function.get("arguments"))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolExecution(call_id, name or "tool", f"Invalid arguments: {exc}", "error")
        canonical = TOOL_ALIASES.get(name.lower(), name)
        for alias, key in ARGUMENT_ALIASES.items():
            if alias in arguments and key not in arguments:
                arguments[key] = arguments.pop(alias)
        if canonical not in {item["function"]["name"] for item in coding_tools()}:
            return ToolExecution(call_id, name or "tool", f"Unknown tool: {name}", "error")

        approval = self._approval(canonical)
        description = self.describe(canonical, arguments)
        if approval == "deny":
            return ToolExecution(call_id, canonical, f"Denied by {self.permission_mode} mode: {description}", "denied")
        if approval == "ask" and (confirm is None or not confirm(description)):
            return ToolExecution(call_id, canonical, f"User declined: {description}", "denied")

        try:
            before = None
            relative = None
            if canonical in {"replace_in_file", "create_file", "delete_file"}:
                path = self._path(_required(arguments, "path"), writable=True)
                relative = self._relative(path)
                before = _read_text(path) if path.exists() else None
            content, changed_path = self._dispatch(canonical, arguments)
        except Exception as exc:
            return ToolExecution(call_id, canonical, f"{type(exc).__name__}: {exc}", "error")
        patch = None
        if changed_path and relative is not None:
            self._originals.setdefault(relative, before)
            after = _read_text(path) if path.exists() else None
            patch = self._diff(relative, before, after)
        return ToolExecution(call_id, canonical, content, "done", changed_path, patch)

    @staticmethod
    def _diff(path: str, before: Optional[str], after: Optional[str]) -> str:
        return "".join(difflib.unified_diff(
            (before or "").splitlines(keepends=True),
            (after or "").splitlines(keepends=True),
            fromfile=f"a/{path}" if before is not None else "/dev/null",
            tofile=f"b/{path}" if after is not None else "/dev/null",
        ))

    def session_diff(self) -> str:
        patches = []
        for relative, before in self._originals.items():
            path = self._path(relative)
            after = _read_text(path) if path.exists() else None
            patches.append(self._diff(relative, before, after))
        return _limited("\n".join(filter(None, patches)) or "No file-tool changes in this session.")

    def describe(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "run_command":
            # Approval covers the whole command, so none of it may be hidden.
            return f"Run {_visible(str(arguments.get('command') or ''))}"
        path = str(arguments.get("path") or ".")
        labels = {
            "list_files": "List",
            "read_file": "Read",
            "search_code": "Search",
            "replace_in_file": "Edit",
            "create_file": "Create",
            "delete_file": "Delete",
            "git_diff": "Inspect Git changes in",
        }
        return f"{labels.get(name, name)} {_visible(path)}"

    def _approval(self, name: str) -> str:
        mutating = name in {"replace_in_file", "create_file", "delete_file"}
        command = name == "run_command"
        if self.permission_mode == "bypass":
            return "allow"
        if self.permission_mode == "plan":
            return "deny" if mutating or command else "allow"
        if self.permission_mode == "accept-edits":
            return "ask" if command else "allow"
        return "ask" if mutating or command else "allow"

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> tuple[str, Optional[str]]:
        if name == "list_files":
            return self._list_files(arguments), None
        if name == "read_file":
            return self._read_file(arguments), None
        if name == "search_code":
            return self._search_code(arguments), None
        if name == "replace_in_file":
            return self._replace_in_file(arguments)
        if name == "create_file":
            return self._create_file(arguments)
        if name == "delete_file":
            return self._delete_file(arguments)
        if name == "run_command":
            return self._run_command(arguments), None
        if name == "git_diff":
            return self.git_diff(), None
        raise ValueError(f"unsupported tool: {name}")

    def _list_files(self, arguments: dict[str, Any]) -> str:
        base = self._path(arguments.get("path") or ".", must_exist=True)
        if not base.is_dir():
            raise ValueError(f"not a directory: {self._relative(base)}")
        depth = max(1, min(8, int(arguments.get("depth") or 3)))
        rows: list[str] = []
        base_parts = len(base.parts)
        for current, directories, files in os.walk(base):
            current_path = Path(current)
            level = len(current_path.parts) - base_parts
            directories[:] = sorted(
                name for name in directories if name not in SKIP_DIRECTORIES
            )
            if level >= depth:
                directories[:] = []
            for name in directories:
                rows.append(self._relative(current_path / name) + "/")
            for name in sorted(files):
                rows.append(self._relative(current_path / name))
            if len(rows) >= 500:
                rows = rows[:500]
                rows.append("... output limited to 500 entries")
                break
        return "\n".join(rows) if rows else "Directory is empty."

    def _read_file(self, arguments: dict[str, Any]) -> str:
        path = self._path(_required(arguments, "path"), must_exist=True)
        if not path.is_file():
            raise ValueError(f"not a file: {self._relative(path)}")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"file exceeds {MAX_FILE_BYTES} bytes")
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            return "File is empty."
        start = max(1, int(arguments.get("start_line") or 1))
        end = min(len(lines), int(arguments.get("end_line") or start + READ_LINES - 1))
        if end < start:
            raise ValueError("end_line must be greater than or equal to start_line")
        text = _limited(
            "\n".join(
                f"{index:>6}  {_clipped_line(lines[index - 1])}"
                for index in range(start, end + 1)
            )
        )
        if end < len(lines):
            text += (
                f"\n[showing lines {start}-{end} of {len(lines)}; "
                f"continue with start_line={end + 1}]"
            )
        return text

    def _search_code(self, arguments: dict[str, Any]) -> str:
        query = _required(arguments, "query")
        base = self._path(arguments.get("path") or ".", must_exist=True)
        executable = shutil.which("rg")
        if executable is None:
            return self._search_code_python(query, base)
        command = [executable, "--line-number", "--color", "never", "--hidden"]
        for directory in sorted(SKIP_DIRECTORIES):
            command.extend(("--glob", f"!{directory}/**"))
        if arguments.get("glob"):
            command.extend(("--glob", str(arguments["glob"])))
        command.extend(("--", query, str(base)))
        result = subprocess.run(
            command, text=True, capture_output=True, timeout=SEARCH_TIMEOUT_SECONDS
        )
        if result.returncode not in {0, 1}:
            raise RuntimeError((result.stderr or "search failed").strip())
        output = result.stdout.replace(str(self.root) + os.sep, "")
        return _limited(output.strip() or "No matches.")

    def _search_code_python(self, query: str, base: Path) -> str:
        request = {
            "query": query,
            "root": str(self.root),
            "base": str(base),
            "skip": sorted(SKIP_DIRECTORIES),
            "max_bytes": MAX_FILE_BYTES,
            "max_matches": MAX_SEARCH_MATCHES,
        }
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).with_name("code_search.py"))],
                input=json.dumps(request),
                text=True,
                capture_output=True,
                timeout=SEARCH_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"search timed out after {SEARCH_TIMEOUT_SECONDS}s") from exc
        if result.returncode:
            raise RuntimeError((result.stderr or "search failed").strip())
        return _limited("\n".join(json.loads(result.stdout)) or "No matches.")

    def _replace_in_file(self, arguments: dict[str, Any]) -> tuple[str, str]:
        path = self._path(_required(arguments, "path"), must_exist=True, writable=True)
        old = _required(arguments, "old_text")
        new = str(arguments.get("new_text") or "")
        text = _read_text(path)
        if "\r\n" in text:
            # Models write bare newlines; match the file's own line endings.
            old, new = (part.replace("\r\n", "\n").replace("\n", "\r\n") for part in (old, new))
        matches = text.count(old)
        relative = self._relative(path)
        if arguments.get("replace_all") is True and matches:
            _write_text(path, text.replace(old, new))
            return f"Updated {relative} in {matches} places.", relative
        if matches > 1:
            raise ValueError(
                f"old_text must match exactly once; found {matches} matches. "
                "Include more surrounding lines or set replace_all."
            )
        if matches == 0:
            span = _loose_match(text, old)
            if span is None:
                raise ValueError(
                    "old_text must match exactly once; found 0 matches." + _nearest(text, old)
                )
            text = text[: span[0]] + new + text[span[1] :]
        else:
            text = text.replace(old, new, 1)
        _write_text(path, text)
        return f"Updated {relative}.", relative

    def _create_file(self, arguments: dict[str, Any]) -> tuple[str, str]:
        path = self._path(_required(arguments, "path"), writable=True)
        if path.exists():
            raise FileExistsError(
                f"file already exists: {self._relative(path)}; change it with replace_in_file"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_text(path, str(arguments.get("content") or ""))
        relative = self._relative(path)
        return f"Created {relative}.", relative

    def _delete_file(self, arguments: dict[str, Any]) -> tuple[str, str]:
        path = self._path(_required(arguments, "path"), must_exist=True, writable=True)
        if not path.is_file():
            raise ValueError("delete_file only removes files")
        relative = self._relative(path)
        path.unlink()
        return f"Deleted {relative}.", relative

    def _run_command(self, arguments: dict[str, Any]) -> str:
        command = _required(arguments, "command")
        timeout = max(1, min(300, int(arguments.get("timeout_seconds") or 120)))
        try:
            process = subprocess.Popen(
                ["/bin/zsh", "-lc", command],
                cwd=self.root,
                text=True,
                errors="replace",
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise RuntimeError(_limited(f"Timed out after {timeout}s.\n{stdout}\n{stderr}")) from exc
        except OSError as exc:
            raise RuntimeError(f"Unable to start command: {exc}") from exc
        output = "\n".join(
            part for part in (stdout.strip(), stderr.strip()) if part
        )
        result = _limited(f"exit_code={process.returncode}\n{output}".strip())
        if process.returncode:
            raise RuntimeError(result)
        return result

    def git_diff(self) -> str:
        if not (self.root / ".git").exists():
            return "The workspace is not a Git repository."
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=30,
        )
        diff = subprocess.run(
            ["git", "diff", "--"],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=30,
        )
        output = f"status:\n{status.stdout.strip() or '(clean)'}\n\ndiff:\n{diff.stdout.strip() or '(empty)'}"
        return _limited(output)

    def _path(self, value: Any, *, must_exist: bool = False, writable: bool = False) -> Path:
        raw = Path(str(value or ".")).expanduser()
        candidate = (self.root / raw).resolve() if not raw.is_absolute() else raw.resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError("path is outside the selected workspace") from exc
        relative = candidate.relative_to(self.root)
        if ".git" in relative.parts:
            # Its config can hold credentials, and its hooks run code.
            raise PermissionError("file tools cannot access .git")
        if must_exist and not candidate.exists():
            raise FileNotFoundError(self._relative(candidate))
        return candidate

    def _relative(self, path: Path) -> str:
        relative = path.relative_to(self.root)
        return "." if not relative.parts else str(relative)


def _tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    *,
    required: Sequence[str] = (),
) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        parameters["required"] = list(required)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def _arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must be a JSON object")
        return parsed
    return {}


def _required(arguments: dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if value is None or str(value) == "":
        raise ValueError(f"missing required argument: {key}")
    return str(value)


def _limited(text: str) -> str:
    """Keep both ends of long output; test failures are usually at the bottom."""
    if len(text) <= MAX_TOOL_OUTPUT:
        return text
    half = MAX_TOOL_OUTPUT // 2
    removed = len(text) - 2 * half
    return f"{text[:half]}\n... {removed} characters truncated ...\n{text[-half:]}"


def _clipped_line(line: str) -> str:
    if len(line) <= MAX_LINE_CHARS:
        return line
    return f"{line[:MAX_LINE_CHARS]} [{len(line) - MAX_LINE_CHARS} characters truncated]"


def _visible(text: str) -> str:
    """Escape control characters that could hide part of an approval prompt."""
    return "".join(
        character
        if character.isprintable() or character == "\n"
        else character.encode("unicode_escape").decode("ascii")
        for character in text
    )


def _read_text(path: Path) -> str:
    # Disable newline translation so an edit leaves the other lines untouched.
    with path.open(encoding="utf-8", newline="") as file:
        return file.read()


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        file.write(text)


def _loose_match(text: str, old: str) -> Optional[tuple[int, int]]:
    """Find one block of whole lines that differs only in trailing whitespace."""
    lines = text.splitlines(keepends=True)
    wanted = [line.rstrip() for line in old.splitlines()]
    if not any(wanted):
        return None
    starts = [
        index
        for index in range(len(lines) - len(wanted) + 1)
        if all(lines[index + offset].rstrip() == line for offset, line in enumerate(wanted))
    ]
    if len(starts) != 1:
        return None
    begin = sum(map(len, lines[: starts[0]]))
    block = "".join(lines[starts[0] : starts[0] + len(wanted)])
    if not old.endswith(("\n", "\r")):
        block = block.rstrip("\r\n")
    return begin, begin + len(block)


def _nearest(text: str, old: str) -> str:
    """Show the closest line so the model can correct its next attempt."""
    first = next((line.strip() for line in old.splitlines() if line.strip()), "")
    lines = text.splitlines()
    close = difflib.get_close_matches(first, [line.strip() for line in lines], n=1)
    if not close:
        return " Read the file again before editing."
    number = next(index for index, line in enumerate(lines, 1) if line.strip() == close[0])
    return f" The closest line is {number}: {_clipped_line(lines[number - 1])!r}"
