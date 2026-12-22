"""Turn protocol messages into the prompt a text model was trained on."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Iterable, NamedTuple, Optional, Sequence


LOGGER = logging.getLogger("machboost")
Messages = list[dict[str, Any]]
IMAGE_PART_TYPES = {"image_url", "input_image", "image"}
OMITTED_IMAGE = "[image omitted: this model cannot view images]"


class ChatPrompt(NamedTuple):
    text: str
    templated: bool


def content_text(content: Any) -> str:
    """Join the text of a string or a multimodal parts list."""
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        return "" if content is None else str(content)
    return "\n".join(
        str(part.get("text") or "") if isinstance(part, dict) else str(part)
        for part in content
        if not isinstance(part, dict) or part.get("text")
    )


def omit_tool_images(messages: Iterable[dict[str, Any]]) -> Messages:
    """Replace screenshots returned by tools, which a text model cannot read.

    An image the user attached still reaches the caller's own check, so that
    request fails with a clear error instead of being answered blind.
    """
    result = []
    for message in messages:
        content = message.get("content")
        if message.get("tool_images") and isinstance(content, list):
            message = {
                **message,
                "content": [
                    {"type": "text", "text": OMITTED_IMAGE}
                    if isinstance(part, dict) and part.get("type") in IMAGE_PART_TYPES
                    else part
                    for part in content
                ],
            }
        result.append(message)
    return result


def structured_tool_arguments(messages: Iterable[dict[str, Any]]) -> Messages:
    """OpenAI sends arguments as JSON text; templates and Ollama expect objects."""
    result = []
    for message in messages:
        row = dict(message)
        if row.get("tool_calls"):
            row["tool_calls"] = [_structured_call(call) for call in row["tool_calls"]]
        result.append(row)
    return result


def template_messages(messages: Iterable[dict[str, Any]]) -> Messages:
    """Give chat templates plain text and structured tool arguments."""
    result = structured_tool_arguments(messages)
    for row in result:
        row.pop("tool_images", None)
        row["content"] = content_text(row.get("content"))
    return result


def _structured_call(call: Any) -> Any:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
        return call
    try:
        arguments = json.loads(function["arguments"] or "{}")
    except json.JSONDecodeError:
        return call
    if not isinstance(arguments, dict):
        return call
    return {**call, "function": {**function, "arguments": arguments}}


def split_parallel_calls(messages: Sequence[dict[str, Any]]) -> Messages:
    """Rewrite parallel calls as consecutive call and result pairs."""
    result: Messages = []
    index = 0
    while index < len(messages):
        message = messages[index]
        index += 1
        calls = message.get("tool_calls") or ()
        if len(calls) < 2:
            result.append(message)
            continue
        answers = []
        while index < len(messages) and messages[index].get("role") == "tool":
            answers.append(messages[index])
            index += 1
        for position, call in enumerate(calls):
            content = message.get("content", "") if position == 0 else ""
            result.append({**message, "content": content, "tool_calls": [call]})
            matching = [row for row in answers if row.get("tool_call_id") == call.get("id")]
            chosen = matching[:1] or answers[:1]
            result.extend(chosen)
            answers = [row for row in answers if row not in chosen]
        result.extend(answers)
    return result


def leading_system(messages: Sequence[dict[str, Any]]) -> Messages:
    """Gather system text sent mid-conversation into one opening message."""
    system = [row for row in messages if row.get("role") in {"system", "developer"}]
    others = [row for row in messages if row.get("role") not in {"system", "developer"}]
    if not system:
        return others
    text = "\n\n".join(row["content"] for row in system if row["content"])
    return [{"role": "system", "content": text}, *others]


def alternate_roles(messages: Sequence[dict[str, Any]]) -> Messages:
    """Fold system text into the first user turn and merge repeated roles."""
    system = "\n\n".join(
        row["content"] for row in messages if row.get("role") in {"system", "developer"}
    )
    result: Messages = []
    for message in messages:
        if message.get("role") in {"system", "developer"}:
            continue
        row = dict(message)
        if system and row.get("role") == "user":
            row["content"] = f"{system}\n\n{row['content']}"
            system = ""
        previous = result[-1] if result else None
        if (
            previous is not None
            and previous["role"] == row["role"]
            and row["role"] in {"user", "assistant"}
            and not previous.get("tool_calls")
        ):
            joined = "\n\n".join(text for text in (previous["content"], row["content"]) if text)
            result[-1] = {**previous, **row, "content": joined}
        else:
            result.append(row)
    if system:
        result.insert(0, {"role": "user", "content": system})
    return result


# Some templates reject histories others accept. Try the message shapes in
# order of fidelity before giving up on the model's own template.
SHAPES: tuple[Callable[[Sequence[dict[str, Any]]], Messages], ...] = (
    list,
    split_parallel_calls,
    leading_system,
    lambda messages: leading_system(split_parallel_calls(messages)),
    alternate_roles,
    lambda messages: alternate_roles(split_parallel_calls(messages)),
)


def render_chat(
    service: Any,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    enable_thinking: bool | str = False,
) -> ChatPrompt:
    rows = template_messages(messages)
    tokenizer = getattr(service, "tokenizer", None)
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_chat_template):
        failure: Optional[Exception] = None
        for shape in SHAPES:
            try:
                rendered = _apply_template(
                    apply_chat_template, shape(rows), tools, enable_thinking
                )
            except Exception as exc:
                failure = failure or exc
                continue
            if rendered:
                return ChatPrompt(rendered, True)
        if failure is not None and getattr(tokenizer, "chat_template", None):
            LOGGER.warning(
                "chat template failed (%s: %s); using a generic prompt",
                type(failure).__name__,
                failure,
            )
    return ChatPrompt(fallback_chat_prompt(rows, tools=tools), False)


def render_chat_prompt(
    service: Any,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    enable_thinking: bool | str = False,
) -> str:
    return render_chat(
        service, messages, tools=tools, enable_thinking=enable_thinking
    ).text


def _apply_template(
    apply_chat_template: Callable[..., Any],
    messages: Messages,
    tools: Optional[Sequence[dict[str, Any]]],
    enable_thinking: bool | str,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": enable_thinking,
    }
    if tools:
        kwargs["tools"] = list(tools)
    for optional_key in ("enable_thinking", "tools"):
        try:
            return str(apply_chat_template(messages, **kwargs) or "")
        except TypeError:
            # Older tokenizers do not accept every keyword.
            kwargs.pop(optional_key, None)
    return str(apply_chat_template(messages, **kwargs) or "")


def fallback_chat_prompt(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
) -> str:
    lines: list[str] = []
    if tools:
        lines.append(
            "System: Available tools are listed as JSON below. To call tools, emit one "
            "or more <tool_call> objects with name and arguments, then stop."
        )
        lines.append(json.dumps(list(tools), separators=(",", ":"), ensure_ascii=True))
    for message in messages:
        role = str(message.get("role", "user")).strip().capitalize()
        content = content_text(message.get("content"))
        if message.get("tool_calls"):
            calls = json.dumps(message["tool_calls"], separators=(",", ":"))
            content = f"{content}\n{calls}"
        lines.append(f"{role}: {content}")
    lines.append("Assistant:")
    return "\n".join(lines)
