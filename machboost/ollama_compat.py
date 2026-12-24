from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Optional, Sequence

from .generation import ContextWindowError


# With no output cap, keep a quarter of num_ctx free for the answer.
OPEN_ENDED_RESERVE = 4
OLLAMA_OPTION_KEYS = {
    "num_ctx",
    "num_predict",
    "num_keep",
    "seed",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_last_n",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "stop",
    "truncate",
    "shift",
}


# Set by the server for each request. A client that chose them could read whether another
# team member's prompt is cached, from how fast its own answer starts.
SERVER_OPTIONS = frozenset({"_tenant_key", "_prompt_cache_namespace", "_cache_namespace"})


def client_options(options: Any) -> dict[str, Any]:
    """The options a client sent, without those that only the server may set."""
    return {
        key: value for key, value in dict(options or {}).items() if key not in SERVER_OPTIONS
    }


def normalize_ollama_options(payload: dict[str, Any]) -> dict[str, Any]:
    options = {
        key: value
        for key, value in client_options(payload.get("options")).items()
        if value is not None
    }
    for key in OLLAMA_OPTION_KEYS:
        if key in payload and payload[key] is not None and key not in options:
            options[key] = payload[key]
    if "format" in payload:
        options["_format"] = normalize_format(payload["format"])
    if "think" in payload:
        think = payload["think"]
        if not isinstance(think, (bool, str)):
            raise ValueError("think must be a boolean or level string")
        options["_think"] = think
        if isinstance(think, str):
            options["_reasoning_strength"] = think
    if "raw" in payload:
        options["_raw"] = bool(payload["raw"])
    if "system" in payload:
        options["_system"] = str(payload["system"])
    if "template" in payload:
        options["_template"] = str(payload["template"])
    validate_options(options)
    return options


def truncate_prompt(
    service: Any,
    prompt: str,
    *,
    num_ctx: Optional[int],
    max_tokens: int,
    truncate: bool = True,
    num_keep: int = 0,
) -> tuple[str, int]:
    if num_ctx is None:
        return prompt, 0
    budget = int(num_ctx) - max(0, int(max_tokens))
    if budget < 1:
        raise ValueError("num_ctx must leave room for at least one prompt token")
    tokens = tuple(service.encode(prompt))
    if len(tokens) <= budget:
        return prompt, 0
    if not truncate:
        raise ContextWindowError(
            f"prompt is too long: {len(tokens)} tokens > {budget} maximum. "
            f"num_ctx is {num_ctx}; raise it or shorten the prompt."
        )
    keep = min(max(0, int(num_keep)), budget, len(tokens))
    tail_count = budget - keep
    selected = tokens[:keep] + (tokens[-tail_count:] if tail_count else ())
    return str(service.decode(selected, skip_special_tokens=False)), len(tokens) - len(selected)


def _drop_oldest(service: Any, messages: list[dict[str, Any]], excess: int) -> int:
    """Remove the oldest turns until about this many tokens are gone, and at least one.

    Returns how many messages went. System messages and the latest message stay.
    """
    removed = freed = 0
    while freed < excess or not removed:
        oldest = next(
            (
                index
                for index, message in enumerate(messages[:-1])
                if str(message.get("role") or "") != "system"
            ),
            None,
        )
        if oldest is None:
            break
        dropped = [messages.pop(oldest)]
        # A tool result is meaningless without the call it answers.
        while oldest < len(messages) - 1 and messages[oldest].get("role") == "tool":
            dropped.append(messages.pop(oldest))
        removed += len(dropped)
        freed += sum(len(service.encode(str(item.get("content") or ""))) for item in dropped)
    return removed


def truncate_messages(
    service: Any,
    messages: Sequence[dict[str, Any]],
    *,
    render: Callable[[Sequence[dict[str, Any]]], str],
    num_ctx: Optional[int],
    max_tokens: int,
    truncate: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    result = [dict(message) for message in messages]
    if num_ctx is None:
        return result, 0
    budget = int(num_ctx) - max(0, int(max_tokens))
    if budget < 1:
        raise ValueError("num_ctx must leave room for at least one prompt token")

    def token_count() -> int:
        return len(service.encode(render(result)))

    initial = token_count()
    if initial <= budget:
        return result, 0
    if not truncate:
        raise ContextWindowError(
            f"prompt is too long: {initial} tokens > {budget} maximum. "
            f"num_ctx is {num_ctx}; raise it or shorten the chat."
        )
    current = initial
    while current > budget and _drop_oldest(service, result, current - budget):
        # The sizes are estimates, so the rest is counted again as one text.
        current = token_count()
    if current > budget and result:
        target = next(
            (
                message
                for message in reversed(result)
                if str(message.get("role") or "") != "system"
                and isinstance(message.get("content"), str)
            ),
            None,
        )
        if target is None:
            raise ValueError(
                "system messages and chat template exceed num_ctx; increase num_ctx or shorten them"
            )
        content_tokens = tuple(service.encode(str(target["content"])))
        overflow = current - budget
        if overflow >= len(content_tokens):
            target["content"] = ""
        else:
            target["content"] = service.decode(
                content_tokens[overflow:], skip_special_tokens=False
            )
    final = token_count()
    if final > budget:
        raise ValueError(
            "system messages and chat template exceed num_ctx; increase num_ctx or shorten them"
        )
    return result, max(0, initial - final)


def _output_reserve(num_ctx: int, max_tokens: int) -> tuple[int, bool]:
    """Return the space to keep for the answer and whether the cap is open-ended."""
    if 0 <= max_tokens < num_ctx:
        return max_tokens, False
    return max(1, num_ctx // OPEN_ENDED_RESERVE), True


def fit_prompt(
    service: Any,
    prompt: str,
    *,
    num_ctx: int,
    max_tokens: int,
    truncate: bool = True,
    num_keep: int = 0,
) -> tuple[str, int, int]:
    """Fit a prompt into num_ctx. Return the prompt, output limit, and dropped tokens."""
    reserve, open_ended = _output_reserve(num_ctx, max_tokens)
    prompt, dropped = truncate_prompt(
        service,
        prompt,
        num_ctx=num_ctx,
        max_tokens=reserve,
        truncate=truncate,
        num_keep=num_keep,
    )
    if open_ended:
        max_tokens = num_ctx - len(service.encode(prompt))
    return prompt, max_tokens, dropped


def fit_messages(
    service: Any,
    messages: Sequence[dict[str, Any]],
    *,
    render: Callable[[Sequence[dict[str, Any]]], str],
    num_ctx: int,
    max_tokens: int,
    truncate: bool = True,
) -> tuple[list[dict[str, Any]], int, int]:
    """Fit a chat into num_ctx. Return messages, output limit, and dropped tokens."""
    reserve, open_ended = _output_reserve(num_ctx, max_tokens)
    messages, dropped = truncate_messages(
        service,
        messages,
        render=render,
        num_ctx=num_ctx,
        max_tokens=reserve,
        truncate=truncate,
    )
    if open_ended:
        max_tokens = num_ctx - len(service.encode(render(messages)))
    return messages, max_tokens, dropped


def apply_generate_template(prompt: str, options: dict[str, Any]) -> str:
    system = str(options.get("_system") or "")
    template = str(options.get("_template") or "")
    if template:
        return (
            template.replace("{{ .System }}", system)
            .replace("{{.System}}", system)
            .replace("{{ .Prompt }}", prompt)
            .replace("{{.Prompt}}", prompt)
            .replace("{{ .Response }}", "")
            .replace("{{.Response}}", "")
        )
    if system:
        return f"System: {system}\n\nUser: {prompt}\n\nAssistant:"
    return prompt


def structured_output_instruction(format_value: Any) -> str:
    normalized = normalize_format(format_value)
    if normalized is None:
        return ""
    if normalized == "json":
        return "Return only valid JSON. Do not wrap it in Markdown fences."
    return (
        "Return only JSON matching this JSON Schema. Do not wrap it in Markdown fences.\n"
        + json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    )


class JSONFenceFilter:
    """Remove a Markdown fence around streamed JSON, whatever the chunk size."""

    _OPENING = re.compile(r"\s*```[A-Za-z]*[ \t]*\n")
    _POSSIBLE_OPENING = re.compile(r"\s*(?:`{0,2}|```[A-Za-z]*[ \t]*)")
    _CLOSING = re.compile(r"\s*`{0,3}\s*$")

    def __init__(self) -> None:
        self._buffer = ""
        self._started = False
        self._fenced = False

    def feed(self, text: str, *, final: bool = False) -> str:
        self._buffer += text
        if not self._started:
            opening = self._OPENING.match(self._buffer)
            if opening is not None:
                self._fenced = True
                self._buffer = self._buffer[opening.end() :]
            elif not final and self._POSSIBLE_OPENING.fullmatch(self._buffer):
                return ""
            self._started = True
        if not self._fenced:
            ready, self._buffer = self._buffer, ""
            return ready
        end = self._CLOSING.search(self._buffer).start()
        ready, self._buffer = self._buffer[:end], self._buffer[end:]
        if final:
            tail = self._buffer.strip()
            self._buffer = ""
            return ready if tail in {"", "```"} else ready + tail
        return ready


def strip_json_fence(text: str) -> str:
    return JSONFenceFilter().feed(text, final=True)


def validate_structured_output(text: str, format_value: Any) -> Any:
    normalized = normalize_format(format_value)
    if normalized is None:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"model returned invalid JSON: {exc.msg}") from exc
    if isinstance(normalized, dict):
        _validate_schema_value(value, normalized, path="$")
    return value


def normalize_format(value: Any) -> Any:
    if value in (None, ""):
        return None
    if value == "json":
        return "json"
    if isinstance(value, dict):
        return json.loads(json.dumps(value))
    raise ValueError("format must be 'json' or a JSON Schema object")


def normalize_openai_format(payload: dict[str, Any]) -> Any:
    specification = payload.get("response_format")
    if specification is None:
        text = payload.get("text")
        if isinstance(text, dict):
            specification = text.get("format")
    if specification is None:
        return None
    if not isinstance(specification, dict):
        raise ValueError("response format must be an object")

    format_type = str(specification.get("type") or "text")
    if format_type == "text":
        return None
    if format_type == "json_object":
        return "json"
    if format_type != "json_schema":
        raise ValueError(f"unsupported response format type: {format_type}")

    schema = specification.get("schema")
    envelope = specification.get("json_schema")
    if schema is None and isinstance(envelope, dict):
        schema = envelope.get("schema")
    if not isinstance(schema, dict):
        raise ValueError("json_schema response format requires a schema object")
    return normalize_format(schema)


def validate_options(options: dict[str, Any]) -> None:
    """Refuse values that no sampler can use, before the request reaches the model."""
    integer_minimums = {
        "num_ctx": 1,
        "num_predict": -2,
        "num_keep": 0,
        "top_k": 0,
        "repeat_last_n": -1,
    }
    for key, minimum in integer_minimums.items():
        if key not in options:
            continue
        value = int(options[key])
        if value < minimum:
            raise ValueError(f"{key} must be at least {minimum}")
        options[key] = value
    bounded = {"top_p": (0.0, 1.0), "min_p": (0.0, 1.0)}
    for key, (minimum, maximum) in bounded.items():
        if key not in options:
            continue
        value = float(options[key])
        if not math.isfinite(value) or value < minimum or value > maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")
        options[key] = value
    for key in (
        "temperature",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
    ):
        if key not in options:
            continue
        value = float(options[key])
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if key in {"temperature", "repeat_penalty"} and value < 0:
            raise ValueError(f"{key} cannot be negative")
        options[key] = value
    if "stop" in options:
        stop = options["stop"]
        if isinstance(stop, str):
            stop = [stop]
        if not isinstance(stop, (list, tuple)) or not all(
            isinstance(item, str) for item in stop
        ):
            raise ValueError("stop must be a string or list of strings")
        options["stop"] = list(dict.fromkeys(stop))


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "object": lambda item: isinstance(item, dict),
    "array": lambda item: isinstance(item, list),
    "string": lambda item: isinstance(item, str),
    "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
    "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
    "boolean": lambda item: isinstance(item, bool),
    "null": lambda item: item is None,
}


def _validate_schema_value(
    value: Any, schema: Any, *, path: str, root: Optional[dict[str, Any]] = None
) -> None:
    if not isinstance(schema, dict):
        return
    root = schema if root is None else root

    def fail(reason: str) -> None:
        raise ValueError(f"model JSON does not match schema at {path}: {reason}")

    def check(item: Any, child: Any, child_path: str) -> None:
        _validate_schema_value(item, child, path=child_path, root=root)

    def matches(option: Any) -> bool:
        try:
            check(value, option, path)
        except ValueError:
            return False
        return True

    if "$ref" in schema:
        check(value, _resolve_reference(root, str(schema["$ref"])), path)
    expected = schema.get("type")
    kinds = [kind for kind in _as_list(expected) if kind in _TYPE_CHECKS]
    if kinds and not any(_TYPE_CHECKS[kind](value) for kind in kinds):
        fail(f"expected {' or '.join(kinds)}")
    if "enum" in schema and value not in schema["enum"]:
        fail(f"expected one of {json.dumps(schema['enum'])}")
    if "const" in schema and value != schema["const"]:
        fail(f"expected {json.dumps(schema['const'])}")
    for option in schema.get("allOf") or ():
        check(value, option, path)
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if options and not any(matches(option) for option in options):
            fail(f"no {key} option matches")
    if isinstance(value, dict):
        for key in schema.get("required") or ():
            if key not in value:
                fail(f"missing {key}")
        properties = schema.get("properties") or {}
        for key, item in value.items():
            if key in properties:
                check(item, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                fail(f"unexpected {key}")
    if isinstance(value, list):
        for index, item in enumerate(value):
            check(item, schema.get("items"), f"{path}[{index}]")


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _resolve_reference(root: dict[str, Any], reference: str) -> Any:
    if not reference.startswith("#"):
        raise ValueError(f"unsupported schema reference: {reference}")
    target: Any = root
    for part in reference.lstrip("#").strip("/").split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if key:
            target = target.get(key) if isinstance(target, dict) else None
    if target is None:
        raise ValueError(f"unresolved schema reference: {reference}")
    return target
