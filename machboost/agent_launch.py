"""Start terminal coding agents on a MachBoost model.

Each of these agents takes its model from environment variables, so nothing in their own
settings changes: started in the usual way, they work as before.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

TOKEN_VARIABLE = "MACHBOOST_API_TOKEN"
# What a model can read when its server does not say.
DEFAULT_CONTEXT = 32_768
TOOL_CAPABILITIES = frozenset({"tools", "tool_calls"})


@dataclass(frozen=True)
class AgentModel:
    name: str
    context: int = DEFAULT_CONTEXT
    sees_images: bool = False

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "AgentModel":
        return cls(
            str(row["name"]),
            int(row.get("context_length") or DEFAULT_CONTEXT),
            "vision" in _capabilities(row),
        )


class TerminalAgent(Protocol):
    label: str
    command: str

    def environment(self, endpoint: str, model: AgentModel) -> dict[str, Optional[str]]:
        """Variables to set, or with None to leave out. The key is in TOKEN_VARIABLE."""


class ClaudeCode:
    label = "Claude Code"
    command = "claude"

    def environment(self, endpoint: str, model: AgentModel) -> dict[str, Optional[str]]:
        roles = ("FABLE", "OPUS", "SONNET", "HAIKU")
        return {
            "ANTHROPIC_BASE_URL": endpoint,
            "ANTHROPIC_AUTH_TOKEN": f"${TOKEN_VARIABLE}",
            # A key for the real service would take precedence, and be sent here.
            "ANTHROPIC_API_KEY": None,
            "ANTHROPIC_MODEL": model.name,
            **{f"ANTHROPIC_DEFAULT_{role}_MODEL": model.name for role in roles},
            "CLAUDE_CODE_SUBAGENT_MODEL": model.name,
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(model.context),
            # It differs in every request and comes first, so no prompt could be reused.
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        }


class OpenCode:
    label = "OpenCode"
    command = "opencode"

    def environment(self, endpoint: str, model: AgentModel) -> dict[str, Optional[str]]:
        reply = min(model.context // 4, 32_000)
        entry: dict[str, Any] = {
            "name": model.name,
            "tool_call": True,
            "attachment": model.sees_images,
            "limit": {"context": model.context, "output": reply},
        }
        provider = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "MachBoost",
            "options": {"baseURL": f"{endpoint}/v1", "apiKey": f"{{env:{TOKEN_VARIABLE}}}"},
            "models": {model.name: entry},
        }
        chosen = f"machboost/{model.name}"
        settings = {"provider": {"machboost": provider}, "model": chosen, "small_model": chosen}
        return {"OPENCODE_CONFIG_CONTENT": json.dumps(settings)}


class CopilotCLI:
    label = "Copilot CLI"
    command = "copilot"

    def environment(self, endpoint: str, model: AgentModel) -> dict[str, Optional[str]]:
        reply = min(model.context // 4, 32_000)
        return {
            "COPILOT_PROVIDER_TYPE": "openai",
            "COPILOT_PROVIDER_BASE_URL": f"{endpoint}/v1",
            "COPILOT_PROVIDER_API_KEY": f"${TOKEN_VARIABLE}",
            "COPILOT_PROVIDER_WIRE_API": "completions",
            "COPILOT_MODEL": model.name,
            "COPILOT_PROVIDER_MAX_PROMPT_TOKENS": str(model.context - reply),
            "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS": str(reply),
            "COPILOT_PROVIDER_VISION": "true" if model.sees_images else "false",
        }


TERMINAL_AGENTS: dict[str, TerminalAgent] = {
    "claude": ClaudeCode(),
    "opencode": OpenCode(),
    "copilot": CopilotCLI(),
}


def agent_executable(agent: TerminalAgent) -> Optional[Path]:
    found = shutil.which(agent.command)
    return Path(found) if found else None


def agent_environment(
    agent: TerminalAgent, endpoint: str, token: str, model: AgentModel, base: Mapping[str, str]
) -> dict[str, str]:
    result = {**base, TOKEN_VARIABLE: token}
    for name, value in agent.environment(endpoint.rstrip("/"), model).items():
        if value is None:
            result.pop(name, None)
        else:
            result[name] = token if value == f"${TOKEN_VARIABLE}" else value
    return result


def choose_model(rows: Iterable[Mapping[str, Any]], *, asked: bool) -> AgentModel:
    """The first model that can work as an agent, or the one that was asked for."""
    rows = list(rows)
    if not rows:
        raise RuntimeError("no downloaded models; download one first with `machboost pull`")
    able = rows if asked else [row for row in rows if TOOL_CAPABILITIES & _capabilities(row)]
    if not able:
        raise RuntimeError("no downloaded model can use tools, which a coding agent needs")
    return AgentModel.from_row(able[0])


def start_agent(
    agent: TerminalAgent,
    endpoint: str,
    token: str,
    model: AgentModel,
    extra: Sequence[str] = (),
    *,
    execute: Callable[[str, list[str], dict[str, str]], Any] = os.execve,
) -> None:
    """Become the agent, so that the terminal and its signals are entirely its own."""
    executable = agent_executable(agent)
    if executable is None:
        raise RuntimeError(f"{agent.label} is not installed: there is no `{agent.command}` command")
    environment = agent_environment(agent, endpoint, token, model, os.environ)
    execute(str(executable), [agent.command, *map(str, extra)], environment)


def _capabilities(row: Mapping[str, Any]) -> set[str]:
    return {str(item).lower() for item in row.get("capabilities") or ()}
