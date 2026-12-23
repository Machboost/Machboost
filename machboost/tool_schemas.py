"""Make connector tools readable for local models.

Servers describe tools for large hosted models: with references, unions, and long texts.
Chat templates drop some of that, small models trip over it, and dozens of tools can fill
a whole prompt. Only what the model reads changes; calls are still checked by the server.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Sequence

# From the full text down to names and types, until the tools fit.
DETAIL_LEVELS: tuple[tuple[int, int], ...] = ((2_000, 300), (400, 80), (120, 0), (60, 0))
MAX_DEPTH = 5
KEPT_KEYS = ("type", "enum", "const", "properties", "required", "items", "description", "default")


def fit_tools(tools: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Return the tools with as much description as fits in this many characters."""
    fitted = list(tools)
    for tool_chars, field_chars in DETAIL_LEVELS:
        fitted = [_described(tool, tool_chars, field_chars) for tool in tools]
        if len(json.dumps(fitted)) <= limit:
            break
    return fitted


def _described(tool: dict[str, Any], tool_chars: int, field_chars: int) -> dict[str, Any]:
    function = tool["function"]
    schema = function.get("parameters") or {}
    parameters = plain_schema(schema, field_chars=field_chars)
    parameters["type"] = "object"
    parameters.setdefault("properties", {})
    parameters.pop("description", None)
    return {
        **tool,
        "function": {
            **function,
            "description": _shortened(str(function.get("description") or ""), tool_chars),
            "parameters": parameters,
        },
    }


def plain_schema(
    schema: Any,
    *,
    field_chars: int,
    root: Optional[dict[str, Any]] = None,
    depth: int = 0,
) -> dict[str, Any]:
    """Write out references, and reduce a union to its first real choice."""
    if not isinstance(schema, dict) or depth > MAX_DEPTH:
        return {}
    root = schema if root is None else root
    seen = 0
    while isinstance(schema.get("$ref"), str) and seen < MAX_DEPTH:
        outer = {key: value for key, value in schema.items() if key != "$ref"}
        schema = {**_resolved(schema["$ref"], root), **outer}
        seen += 1
    for key in ("anyOf", "oneOf", "allOf"):
        choices = [
            item
            for item in schema.get(key) or ()
            if isinstance(item, dict) and item.get("type") != "null"
        ]
        if choices:
            picked = choices if key == "allOf" else choices[:1]
            merged: dict[str, Any] = {}
            for choice in picked:
                merged.update(
                    plain_schema(choice, field_chars=field_chars, root=root, depth=depth + 1)
                )
            schema = {**merged, **{name: value for name, value in schema.items() if name != key}}
    plain = {key: schema[key] for key in KEPT_KEYS if key in schema}
    kinds = plain.get("type")
    if isinstance(kinds, list):
        plain["type"] = next((kind for kind in kinds if kind != "null"), "string")
    if plain.get("default") is None:
        plain.pop("default", None)
    text = _shortened(str(plain.pop("description", "") or ""), field_chars)
    if text:
        plain["description"] = text
    if isinstance(plain.get("properties"), dict):
        plain["properties"] = {
            name: plain_schema(value, field_chars=field_chars, root=root, depth=depth + 1)
            for name, value in plain["properties"].items()
        }
    if isinstance(plain.get("items"), dict):
        plain["items"] = plain_schema(
            plain["items"], field_chars=field_chars, root=root, depth=depth + 1
        )
    return plain


def _resolved(reference: str, root: dict[str, Any]) -> dict[str, Any]:
    if not reference.startswith("#/"):
        return {}
    found: Any = root
    for part in reference[2:].split("/"):
        found = found.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(found, dict) else None
    return found if isinstance(found, dict) else {}


def _shortened(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return f"{text[: limit - 1].rstrip()}…" if limit > 1 else ""
