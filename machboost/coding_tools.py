"""The coding tools a model is offered, and how loosely its calls may be written.

Local models pay for every token of these definitions, so they say only what a model
needs to choose and call a tool. Smaller models also carry over names from other
agents, so calls are normalized before anything decides on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
import json
import re
from typing import Any, Iterable

READ = "read"
EDIT = "edit"
COMMAND = "command"
NETWORK = "network"

SECRET_FILES = (
    ".env", ".env.*", "*.env", ".netrc", ".npmrc", ".pypirc", ".pgpass", ".htpasswd",
    "*.pem", "*.key", "*.p12", "*.pfx", "*.keychain-db", "id_rsa", "id_dsa", "id_ecdsa",
    "id_ed25519", "credentials", "credentials.json", "secrets.json",
)
SECRET_FILE_TEMPLATES = ("*.example", "*.sample", "*.template", "*.dist")

TOOL_ALIASES = {
    "bash": "run_command",
    "shell": "run_command",
    "exec": "run_command",
    "execute_command": "run_command",
    "run": "run_command",
    "terminal": "run_command",
    "read": "read_file",
    "cat": "read_file",
    "view": "read_file",
    "open_file": "read_file",
    "grep": "search_code",
    "search": "search_code",
    "search_files": "search_code",
    "glob": "list_files",
    "find": "list_files",
    "find_files": "list_files",
    "ls": "list_files",
    "list_directory": "list_files",
    "edit": "replace_in_file",
    "edit_file": "replace_in_file",
    "multi_edit": "replace_in_file",
    "multiedit": "replace_in_file",
    "str_replace": "replace_in_file",
    "write": "write_file",
    "create_file": "write_file",
    "overwrite_file": "write_file",
    "patch": "apply_patch",
    "applypatch": "apply_patch",
    "remove_file": "delete_file",
    "todo": "update_plan",
    "todo_write": "update_plan",
    "todowrite": "update_plan",
    "search_web": "web_search",
    "internet_search": "web_search",
    "fetch": "read_web_page",
    "webfetch": "read_web_page",
    "web_fetch": "read_web_page",
    "fetch_url": "read_web_page",
    "bash_output": "background_command",
    "kill_shell": "background_command",
}
ARGUMENT_ALIASES = {
    "file_path": "path",
    "filepath": "path",
    "file": "path",
    "filename": "path",
    "directory": "path",
    "dir": "path",
    "old_string": "old_text",
    "old_str": "old_text",
    "old": "old_text",
    "new_string": "new_text",
    "new_str": "new_text",
    "new": "new_text",
    "file_text": "content",
    "contents": "content",
    "cmd": "command",
    "timeout": "timeout_seconds",
    "run_in_background": "background",
    "is_background": "background",
    "todos": "steps",
    "plan": "steps",
    "items": "steps",
    "process_id": "id",
    "shell_id": "id",
    "patch_text": "patch",
    "diff": "patch",
}
# The same word means different things to different tools.
TOOL_ARGUMENT_ALIASES = {
    "search_code": {
        "pattern": "query", "regex": "query", "include": "glob", "file_pattern": "glob",
    },
    "list_files": {"glob": "pattern", "query": "pattern"},
    "apply_patch": {"input": "patch", "content": "patch"},
}
QUOTES = " \"'"
CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


@dataclass(frozen=True)
class Tool:
    name: str
    effect: str
    description: str
    properties: dict[str, Any]
    required: tuple[str, ...] = ()
    # The same call returns the same result until something changes the repository.
    repeatable: bool = False
    # Accepted but not offered, because local models do worse with it than without.
    offered: bool = True
    unoffered_properties: frozenset[str] = frozenset()

    def definition(self) -> dict[str, Any]:
        parameters: dict[str, Any] = {
            "type": "object",
            "properties": {
                name: value
                for name, value in self.properties.items()
                if name not in self.unoffered_properties
            },
        }
        if self.required:
            parameters["required"] = list(self.required)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


def _string(description: str = "") -> dict[str, Any]:
    return {"type": "string", **({"description": description} if description else {})}


TOOLS = (
    Tool(
        "list_files",
        READ,
        "List files, or find them by name with a glob pattern.",
        {
            "path": _string("Directory; default is the workspace root."),
            "pattern": _string("Such as *.py or src/**/*.ts."),
            "depth": {"type": "integer"},
        },
        repeatable=True,
    ),
    Tool(
        "read_file",
        READ,
        "Read a text file with line numbers, or the text of a PDF, Word, Excel, PowerPoint, "
        "RTF, or EPUB file.",
        {
            "path": _string(),
            "page": {
                "type": "integer",
                "description": "Only for documents: the page, sheet, or slide to start at.",
            },
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ("path",),
        repeatable=True,
    ),
    Tool(
        "search_code",
        READ,
        "Search file contents with a regular expression.",
        {
            "query": _string(),
            "path": _string("File or directory to search in."),
            "glob": _string("Only these files, such as *.py."),
        },
        ("query",),
        repeatable=True,
    ),
    Tool(
        "replace_in_file",
        EDIT,
        "Edit a file by replacing exact text that occurs once, "
        "or every occurrence with replace_all.",
        {
            "path": _string(),
            "old_text": _string("Text to replace, without line numbers."),
            "new_text": _string(),
            "replace_all": {"type": "boolean"},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"old_text": _string(), "new_text": _string()},
                },
            },
        },
        ("path",),
        unoffered_properties=frozenset({"edits"}),
    ),
    Tool(
        "write_file",
        EDIT,
        "Create a new file. Change an existing file with replace_in_file, which is much faster.",
        {"path": _string(), "content": _string()},
        ("path", "content"),
    ),
    Tool(
        "apply_patch",
        EDIT,
        "Change several files at once. Format:\n*** Begin Patch\n*** Update File: a.py\n"
        "@@ def f():\n unchanged line\n-old line\n+new line\n*** Add File: b.py\n+line\n"
        "*** Delete File: c.py\n*** End Patch",
        {"patch": _string()},
        ("patch",),
        offered=False,
    ),
    Tool("delete_file", EDIT, "Delete one file.", {"path": _string()}, ("path",)),
    Tool(
        "run_command",
        COMMAND,
        "Run a shell command in the workspace. "
        "Set background for servers and watchers that keep running.",
        {
            "command": _string(),
            "timeout_seconds": {"type": "integer", "description": "Default 120, at most 600."},
            "background": {"type": "boolean"},
        },
        ("command",),
    ),
    Tool(
        "background_command",
        READ,
        "Read new output of a background command, or stop it.",
        {
            "id": _string("Such as bg1."),
            "action": {"type": "string", "enum": ["output", "stop"]},
            "wait_seconds": {"type": "integer"},
        },
        ("id", "action"),
    ),
    Tool(
        "git_diff",
        READ,
        "Show Git status and uncommitted changes.",
        {"path": _string()},
        repeatable=True,
    ),
    Tool(
        "web_search",
        NETWORK,
        "Search the web for titles, addresses, and short excerpts.",
        {"query": _string()},
        ("query",),
    ),
    Tool(
        "read_web_page",
        NETWORK,
        "Read a public web page as text, such as documentation.",
        {"url": _string()},
        ("url",),
    ),
    Tool(
        "update_plan",
        READ,
        "Show the user your plan for work with several steps. Send every step each time.",
        {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": _string(),
                        "status": {"type": "string", "enum": ["pending", "in_progress", "done"]},
                    },
                },
            }
        },
        ("steps",),
        offered=False,
    ),
)
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


def coding_tools() -> list[dict[str, Any]]:
    return [tool.definition() for tool in TOOLS if tool.offered]


def canonical_name(name: str) -> str:
    plain = CAMEL_CASE.sub("_", name.strip().rpartition(".")[2]).replace("-", "_").lower()
    return TOOL_ALIASES.get(plain, plain)


def normalized_arguments(tool: str, value: Any) -> dict[str, Any]:
    """Return arguments under the names and types the tool expects."""
    if isinstance(value, str) and value.strip():
        try:
            value = json.loads(value, strict=False)
        except ValueError:
            required = TOOLS_BY_NAME[tool].required if tool in TOOLS_BY_NAME else ()
            # A lone argument is sometimes sent bare instead of as an object.
            if len(required) != 1 or value.lstrip().startswith(("{", "[")):
                raise
            value = {required[0]: value}
    if not value:
        return {}
    if isinstance(value, list) and tool == "update_plan":
        value = {"steps": value}
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    known = TOOLS_BY_NAME[tool].properties if tool in TOOLS_BY_NAME else {}
    aliases = {**ARGUMENT_ALIASES, **TOOL_ARGUMENT_ALIASES.get(tool, {})}
    result: dict[str, Any] = {}
    for key, item in value.items():
        name = CAMEL_CASE.sub("_", str(key)).lower()
        if name not in known:
            name = aliases.get(name, name)
        if name not in result or key == name:
            result[name] = item
    return {key: _typed(item, known.get(key, {}).get("type")) for key, item in result.items()}


def _typed(value: Any, wanted: Any) -> Any:
    if wanted == "boolean" and isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    if wanted == "array" and isinstance(value, str):
        try:
            value = json.loads(value, strict=False)
        except ValueError:
            return [line for line in value.splitlines() if line.strip()]
    if wanted == "array" and isinstance(value, dict):
        return [value]
    return value


def is_secret_name(name: str) -> bool:
    name = name.lower()
    return any(fnmatch(name, pattern) for pattern in SECRET_FILES) and not any(
        fnmatch(name, pattern) for pattern in SECRET_FILE_TEMPLATES
    )


def glob_expression(pattern: str) -> str:
    """Translate globs, separated by commas, to an expression for workspace paths."""
    outside_braces = re.split(r"[,;]\s*(?![^{]*\})", pattern.strip("[]"))
    return "|".join(
        f"(?:{_glob_expression(part.strip(QUOTES))})" for part in outside_braces if part.strip(QUOTES)
    ) or ".*"


def _glob_expression(pattern: str) -> str:
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            parts.append(".*")
            index += 2
        elif pattern[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            parts.append("[^/]")
            index += 1
        elif pattern[index] == "{" and "}" in pattern[index:]:
            end = pattern.index("}", index)
            choices = pattern[index + 1 : end].split(",")
            parts.append("(?:" + "|".join(re.escape(choice) for choice in choices) + ")")
            index = end + 1
        else:
            parts.append(re.escape(pattern[index]))
            index += 1
    prefix = "" if "/" in pattern.strip("/") else "(?:.*/)?"
    return prefix + "".join(parts).removeprefix(re.escape("./"))


def plan_steps(items: Iterable[Any]) -> list[tuple[str, str]]:
    """Read plan steps, however the model spelled their fields."""
    steps = []
    for item in items:
        if isinstance(item, str):
            item = {"step": item}
        if not isinstance(item, dict):
            continue
        text = next(
            (str(item[key]).strip() for key in ("step", "content", "title", "task", "text") if item.get(key)),
            "",
        )
        status = str(item.get("status") or "pending").strip().lower().replace(" ", "_")
        if status in {"done", "completed", "complete", "finished"}:
            status = "done"
        elif status not in {"in_progress", "pending"}:
            status = "pending"
        if text:
            steps.append((text, status))
    return steps


