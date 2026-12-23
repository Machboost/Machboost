"""Recognise tool calls in the output formats used by open model families.

Each family has one parser. ``ToolAwareTextStream`` feeds generated text through
them, hides complete calls from visible output, and returns anything it cannot
parse to the reader as text, so a malformed call is never silently lost.
"""

from __future__ import annotations

import ast
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence


TOOL_NAME = r"[A-Za-z_][\w.-]*"
MAX_HEADER_CHARS = 256
_JSON = json.JSONDecoder(strict=False)
_WHITESPACE = re.compile(r"\s*")


@dataclass(frozen=True)
class ParsedBlock:
    """A closed protocol block. No calls means the block was malformed."""

    end: int
    calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ParseContext:
    # None means the caller did not say which tools exist.
    tools: Optional[Mapping[str, Mapping[str, Any]]] = None
    recipient: str = ""

    @classmethod
    def from_tools(cls, tools: Optional[Iterable[Mapping[str, Any]]]) -> "ParseContext":
        if tools is None:
            return cls()
        declared: dict[str, Mapping[str, Any]] = {}
        for tool in tools:
            function = tool.get("function") if isinstance(tool, Mapping) else None
            function = function if isinstance(function, Mapping) else tool
            name = str(function.get("name") or "")
            if name:
                declared[name] = function.get("parameters") or {}
        return cls(tools=declared)

    def declares(self, name: str) -> bool:
        return self.tools is None or name in self.tools

    def argument_type(self, tool: str, argument: str) -> Optional[str]:
        schema = (self.tools or {}).get(tool) or {}
        properties = schema.get("properties")
        definition = properties.get(argument) if isinstance(properties, Mapping) else None
        kind = definition.get("type") if isinstance(definition, Mapping) else None
        return kind if isinstance(kind, str) else None


class ToolCallParser(Protocol):
    """Parse one family's block, starting at one of its openers."""

    openers: tuple[str, ...]
    # Without closers a block can only be recognised once generation has ended.
    closers: tuple[str, ...]

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        """Return the block at the start of text, or None to wait for more."""
        ...


def normalized_tool_call(value: Any, *, fallback_name: str = "") -> Optional[dict[str, Any]]:
    function = value.get("function") if isinstance(value, dict) else None
    function = function if isinstance(function, dict) else value
    if not isinstance(function, dict):
        return None
    name = str(function.get("name") or fallback_name).strip().strip("\"'")
    name = name.split("<|", 1)[0].strip()
    if re.fullmatch(TOOL_NAME, name) is None:
        return None
    # Llama calls this field "parameters".
    arguments = function.get("arguments", function.get("parameters"))
    if arguments is None or arguments == "":
        arguments = {}
    if isinstance(arguments, str):
        try:
            arguments = _JSON.decode(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    identifier = value.get("id") if isinstance(value, dict) else None
    return {
        "id": str(identifier or f"call_{uuid.uuid4().hex[:24]}"),
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, separators=(",", ":"), ensure_ascii=True),
        },
    }


def _skip_space(text: str, index: int) -> int:
    return _WHITESPACE.match(text, index).end()


def _closing_end(text: str, closer: str, *, final: bool) -> Optional[int]:
    index = text.lower().find(closer)
    if index >= 0:
        return index + len(closer)
    return len(text) if final else None


def _typed_value(raw: str, kind: Optional[str], *, untyped_as_json: bool) -> Any:
    if kind == "string" or (kind is None and not untyped_as_json):
        return raw
    try:
        return _JSON.decode(raw.strip())
    except json.JSONDecodeError:
        if kind == "boolean" and raw.strip().lower() in {"true", "false"}:
            return raw.strip().lower() == "true"
        return raw


def _strip_newline(raw: str) -> str:
    raw = raw[1:] if raw.startswith("\n") else raw
    return raw[:-1] if raw.endswith("\n") else raw


class XMLFunctionParser:
    """Qwen3-Coder and Qwen3.5: ``<function=name><parameter=key>value</parameter>``."""

    openers = ("<function=",)
    closers = ("</function>",)
    _head = re.compile(rf"<function=\s*(?P<name>{TOOL_NAME})\s*>", re.I)
    # A value may itself mention a closing tag, so require what must follow it.
    _parameter = re.compile(
        r"\s*<parameter=(?P<key>[^>\n]+)>(?P<value>.*?)</parameter>"
        r"(?=\s*(?:<parameter=|</function>))",
        re.S | re.I,
    )
    _tail = re.compile(r"\s*</function>", re.I)
    _wrapper_end = "</tool_call>"

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        parsed = self.parse(text, context)
        if parsed is None:
            if not final:
                return None
            return ParsedBlock(_closing_end(text, self.closers[0], final=True))
        call, end = parsed
        # Some checkpoints omit <tool_call> but still close it.
        rest = text[end:].lstrip().lower()
        if rest.startswith(self._wrapper_end):
            end = _skip_space(text, end) + len(self._wrapper_end)
        elif not final and self._wrapper_end.startswith(rest):
            return None
        return ParsedBlock(end, (call,))

    def parse(
        self, text: str, context: ParseContext
    ) -> Optional[tuple[dict[str, Any], int]]:
        head = self._head.match(text)
        if head is None:
            return None
        name = head.group("name")
        arguments: dict[str, Any] = {}
        index = head.end()
        while match := self._parameter.match(text, index):
            key = match.group("key").strip()
            arguments[key] = _typed_value(
                _strip_newline(match.group("value")),
                context.argument_type(name, key),
                untyped_as_json=False,
            )
            index = match.end()
        tail = self._tail.match(text, index)
        if tail is None:
            return None
        call = normalized_tool_call({"name": name, "arguments": arguments})
        return None if call is None else (call, tail.end())


class HermesParser:
    """``<tool_call>`` blocks: Hermes and Qwen JSON, Qwen-Coder XML, GLM, Muse."""

    openers = ("<tool_call>", "<tool_call ", "<tool_call\n")
    closers = ("</tool_call>",)
    _close = re.compile(r"[\s}]*</tool_call>", re.I)
    _glm_name = re.compile(rf"\s*(?P<name>{TOOL_NAME})\s*(?=<arg_key>|</tool_call>|$)")
    _prose = re.compile(rf"(?:{TOOL_NAME}\s+[^<\s]|[^A-Za-z_<\s])")
    _glm_argument = re.compile(
        r"\s*<arg_key>(?P<key>.*?)</arg_key>\s*<arg_value>(?P<value>.*?)</arg_value>"
        r"(?=\s*(?:<arg_key>|</tool_call>|$))",
        re.S,
    )

    def __init__(self) -> None:
        self._xml = XMLFunctionParser()

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        if text[len("<tool_call")] != ">":
            return self._attributes(text, context, final=final)
        start = _skip_space(text, len("<tool_call>"))
        if text[start : start + 1] in {"{", "["}:
            return self._json(text, start, context, final=final)
        if text[start:].lower().startswith("<function="):
            parsed = self._xml.parse(text[start:], context)
            if parsed is not None:
                call, end = parsed
                return self._closed(text, start + end, (call,), final=final)
            return self._malformed(text, final=final)
        return self._glm(text, start, context, final=final)

    def _closed(
        self, text: str, end: int, calls: tuple[dict[str, Any], ...], *, final: bool
    ) -> Optional[ParsedBlock]:
        """Accept parsed calls once their closing tag, or the end of output, follows."""
        close = self._close.match(text, end)
        if close is not None:
            return ParsedBlock(close.end(), calls)
        if final and not text[end:].strip():
            return ParsedBlock(len(text), calls)
        return self._malformed(text, final=final)

    def _malformed(self, text: str, *, final: bool) -> Optional[ParsedBlock]:
        # A closing tag inside an unfinished string is indistinguishable from
        # the real one until generation ends.
        if not final:
            return None
        return ParsedBlock(_closing_end(text, self.closers[0], final=True))

    def _json(
        self, text: str, start: int, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        try:
            value, end = _JSON.raw_decode(text, start)
        except json.JSONDecodeError:
            repaired = self._repair(text, start)
            if repaired is None:
                return self._malformed(text, final=final)
            value, end = repaired
        calls = tuple(
            normalized_tool_call(item, fallback_name=context.recipient)
            for item in (value if isinstance(value, list) else [value])
        )
        if not calls or None in calls:
            close = self._close.match(text, end)
            if close is not None:
                return ParsedBlock(close.end())
            return self._malformed(text, final=final)
        return self._closed(text, end, calls, final=final)

    def _repair(self, text: str, start: int) -> Optional[tuple[Any, int]]:
        """Small models often drop the last brace. Only trust that before a tag."""
        close = text.lower().find(self.closers[0], start)
        if close < 0:
            return None
        body = text[start:close].rstrip()
        for missing in ("}", "}}"):
            try:
                return _JSON.decode(body + missing), close
            except json.JSONDecodeError:
                continue
        return None

    def _attributes(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        """Muse: ``<tool_call name="x" arguments={...}></tool_call>``."""
        name = re.match(r"<tool_call\s+(?:[^>]*?\s)?name\s*=\s*([\"'])(.*?)\1", text, re.S)
        label = name.group(2) if name else context.recipient
        arguments: Any = {}
        index = name.end() if name else len("<tool_call")
        match = re.compile(r"[^>{]*?\barguments\s*=\s*", re.S).match(text, index)
        if match:
            index = match.end()
            if text[index : index + 1] in {"'", '"'}:
                quote = text[index]
                closing = text.find(quote + ">", index + 1)
                if closing < 0:
                    return self._malformed(text, final=final)
                arguments, index = text[index + 1 : closing], closing + 1
            else:
                try:
                    arguments, index = _JSON.raw_decode(text, index)
                except json.JSONDecodeError:
                    return self._malformed(text, final=final)
        opened = re.compile(r"\s*>").match(text, index)
        call = normalized_tool_call({"name": label, "arguments": arguments})
        if opened is None:
            return self._malformed(text, final=final)
        body_end = text.lower().find(self.closers[0], opened.end())
        body = text[opened.end() : body_end if body_end >= 0 else len(text)].strip()
        if body:
            try:
                call = normalized_tool_call(_JSON.decode(body), fallback_name=label)
            except json.JSONDecodeError:
                return self._malformed(text, final=final)
        if call is None:
            return self._malformed(text, final=final)
        end = body_end if body_end >= 0 else len(text)
        return self._closed(text, end, (call,), final=final)

    def _glm(
        self, text: str, start: int, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        head = self._glm_name.match(text, start)
        if head is None:
            if self._prose.match(text, start):
                # The answer is discussing the tag; keep looking after it.
                return ParsedBlock(len("<tool_call>"))
            return self._malformed(text, final=final)
        name = head.group("name")
        arguments: dict[str, Any] = {}
        index = head.end()
        while match := self._glm_argument.match(text, index):
            key = match.group("key").strip()
            arguments[key] = _typed_value(
                match.group("value"),
                context.argument_type(name, key),
                untyped_as_json=True,
            )
            index = match.end()
        if not arguments and (context.tools is None or name not in context.tools):
            # A lone word is only a call when it names a real tool.
            close = self._close.match(text, index)
            return ParsedBlock(close.end()) if close else self._malformed(text, final=final)
        call = normalized_tool_call({"name": name, "arguments": arguments})
        return self._closed(text, index, (call,), final=final)


class _GemmaValueParser:
    """Parse Gemma's delimiter-safe tool argument notation."""

    string_delimiter = '<|"|>'
    _next_argument = re.compile(r",\s*[A-Za-z_]\w*\s*:")

    def __init__(self, text: str, index: int = 0) -> None:
        self.text = text
        self.index = index

    def parse(self) -> Any:
        value = self.value()
        self._whitespace()
        if self.index != len(self.text):
            raise ValueError("unexpected trailing Gemma tool arguments")
        return value

    def value(self) -> Any:
        self._whitespace()
        if self.text.startswith(self.string_delimiter, self.index):
            return self._delimited_string()
        if self._current() == "{":
            return self._object()
        if self._current() == "[":
            return self._array()
        if self._current() == '"':
            return self._json_string()
        return self._scalar()

    def _json_string(self) -> str:
        value, self.index = _JSON.raw_decode(self.text, self.index)
        return value

    def _object(self) -> dict[str, Any]:
        self._consume("{")
        result: dict[str, Any] = {}
        self._whitespace()
        if self._current() == "}":
            self.index += 1
            return result
        while True:
            key = self._key()
            self._whitespace()
            self._consume(":")
            result[key] = self.value()
            self._whitespace()
            if self._current() == "}":
                self.index += 1
                return result
            self._consume(",")

    def _array(self) -> list[Any]:
        self._consume("[")
        result: list[Any] = []
        self._whitespace()
        if self._current() == "]":
            self.index += 1
            return result
        while True:
            result.append(self.value())
            self._whitespace()
            if self._current() == "]":
                self.index += 1
                return result
            # Gemma sometimes forgets to close a list of objects before the next argument.
            if isinstance(result[-1], dict) and self._next_argument.match(self.text, self.index):
                return result
            self._consume(",")

    def _key(self) -> str:
        self._whitespace()
        if self.text.startswith(self.string_delimiter, self.index):
            return self._delimited_string()
        if self._current() == '"':
            return self._json_string()
        start = self.index
        while self.index < len(self.text) and self.text[self.index] not in ":{}[],":
            self.index += 1
        key = self.text[start : self.index].strip()
        if not key:
            raise ValueError("Gemma tool argument key is empty")
        return key

    def _delimited_string(self) -> str:
        self.index += len(self.string_delimiter)
        end = self.text.find(self.string_delimiter, self.index)
        if end < 0:
            raise ValueError("unterminated Gemma tool string")
        value = self.text[self.index : end]
        self.index = end + len(self.string_delimiter)
        return value

    def _scalar(self) -> Any:
        start = self.index
        while self.index < len(self.text) and self.text[self.index] not in ",]}":
            self.index += 1
        raw = self.text[start : self.index].strip()
        if not raw:
            raise ValueError("Gemma tool argument value is empty")
        lowered = raw.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        if lowered in {"null", "none"}:
            return None
        for convert in (int, float):
            try:
                return convert(raw)
            except ValueError:
                continue
        return raw

    def _current(self) -> str:
        return self.text[self.index] if self.index < len(self.text) else ""

    def _consume(self, expected: str) -> None:
        self._whitespace()
        if not self.text.startswith(expected, self.index):
            raise ValueError(f"expected {expected!r} in Gemma tool arguments")
        self.index += len(expected)

    def _whitespace(self) -> None:
        self.index = _skip_space(self.text, self.index)


class GemmaParser:
    """Gemma 4: ``<|tool_call>call:name{key:<|"|>value<|"|>}<tool_call|>``."""

    openers = ("<|tool_call>",)
    closers = ("<tool_call|>",)
    _head = re.compile(rf"<\|tool_call>\s*call:(?P<name>{TOOL_NAME})\s*(?=\{{)", re.I)

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        head = self._head.match(text)
        if head is not None:
            arguments = _GemmaValueParser(text, head.end())
            try:
                value = arguments.value()
            except ValueError:
                value = None
            end = _skip_space(text, arguments.index)
            closed = text[end:].lower().startswith(self.closers[0])
            if isinstance(value, dict) and (closed or (final and end == len(text))):
                call = normalized_tool_call(
                    {"name": head.group("name"), "arguments": value}
                )
                return ParsedBlock(end + (len(self.closers[0]) if closed else 0), (call,))
        if not final:
            return None
        return ParsedBlock(_closing_end(text, self.closers[0], final=True))


class InvokeParser:
    """Muse (atem) and MiniMax: ``<invoke name="x"><parameter name="k">v``."""

    openers = ("<atem:function_calls>", "<minimax:tool_call>")
    closers = ("</atem:function_calls>", "</minimax:tool_call>")
    _invoke = re.compile(
        r"<(?:atem:)?invoke\s+name=([\"']?)(?P<name>[^\"'>]*)\1\s*>"
        r"(?P<body>.*?)</(?:atem:)?invoke>",
        re.S | re.I,
    )
    _parameter = re.compile(
        r"<(?:atem:)?parameter\s+name=([\"']?)(?P<name>[^\"'>]*)\1\s*>"
        r"(?P<body>.*?)</(?:atem:)?parameter>",
        re.S | re.I,
    )

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        closer = self.closers[0 if text.lower().startswith(self.openers[0]) else 1]
        end = _closing_end(text, closer, final=final)
        if end is None:
            return None
        calls = []
        for invoke in self._invoke.finditer(text, 0, end):
            name = invoke.group("name")
            arguments = {
                item.group("name"): _typed_value(
                    item.group("body").strip(),
                    context.argument_type(name, item.group("name")),
                    untyped_as_json=True,
                )
                for item in self._parameter.finditer(invoke.group("body"))
            }
            calls.append(normalized_tool_call({"name": name, "arguments": arguments}))
        return ParsedBlock(end, () if None in calls else tuple(calls))


class MistralParser:
    """``[TOOL_CALLS][{...}]`` and ``[TOOL_CALLS]name[ARGS]{...}``."""

    openers = ("[tool_calls]",)
    closers: tuple[str, ...] = ()
    _named = re.compile(
        rf"(?:\[TOOL_CALLS\])?\s*(?P<name>{TOOL_NAME})"
        r"(?:\[CALL_ID\][\w-]+)?\s*(?:\[ARGS\])?\s*(?=\{)"
    )

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        if not final:
            return None
        index = _skip_space(text, len(self.openers[0]))
        calls: list[Optional[dict[str, Any]]] = []
        try:
            if text[index : index + 1] in {"[", "{"}:
                value, index = _JSON.raw_decode(text, index)
                items = value if isinstance(value, list) else [value]
                calls = [normalized_tool_call(item) for item in items]
            else:
                while match := self._named.match(text, index):
                    value, index = _JSON.raw_decode(text, match.end())
                    calls.append(
                        normalized_tool_call(
                            {"name": match.group("name"), "arguments": value}
                        )
                    )
                    index = _skip_space(text, index)
        except json.JSONDecodeError:
            return ParsedBlock(len(text))
        if not calls or None in calls:
            return ParsedBlock(len(text))
        return ParsedBlock(index, tuple(calls))


class HarmonyParser:
    """gpt-oss: ``<|channel|>commentary to=functions.name ... <|message|>{...}``."""

    openers = (
        "<|channel|>commentary to=",
        "<|channel|>analysis to=",
        "<|start|>assistant<|channel|>commentary to=",
        "<|start|>assistant<|channel|>analysis to=",
        "<|start|>assistant to=functions.",
        "assistant to=functions.",
        "to=functions.",
    )
    closers = ("<|call|>", "<|end|>", "<|return|>", "<|start|>")
    _head = re.compile(
        rf"[^{{]*?\bto=(?:functions\.)?(?P<name>{TOOL_NAME})[^{{]*?<\|message\|>\s*", re.S
    )
    _close = re.compile(r"\s*(?:<\|(?:call|end|return)\|>|(?=<\|start\|>)|$)")

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        head = self._head.match(text)
        if head is not None:
            try:
                value, end = _JSON.raw_decode(text, head.end())
            except json.JSONDecodeError:
                value, end = None, 0
            close = self._close.match(text, end)
            if value is not None and close is not None and (final or close.end() > end):
                call = normalized_tool_call(
                    {"name": head.group("name"), "arguments": value}
                )
                if call is not None:
                    return ParsedBlock(close.end(), (call,))
        return ParsedBlock(len(text)) if final else None


class PythonicParser:
    """Llama 3.2/4 and LFM: ``[name(key="value")]``."""

    openers = ("<|python_start|>", "<|tool_call_start|>")
    closers = ("<|python_end|>", "<|tool_call_end|>")

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        position = 0 if text.lower().startswith(self.openers[0]) else 1
        end = _closing_end(text, self.closers[position], final=final)
        if end is None:
            return None
        body = text[len(self.openers[position]) : end]
        closer = self.closers[position]
        body = body[: -len(closer)] if body.lower().endswith(closer) else body
        return ParsedBlock(end, self.parse(body, context) or parse_json_calls(body, context))

    @staticmethod
    def parse(text: str, context: ParseContext) -> tuple[dict[str, Any], ...]:
        try:
            expression = ast.parse(text.strip(), mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return ()
        nodes = expression.elts if isinstance(expression, ast.List) else [expression]
        calls = []
        for node in nodes:
            if not isinstance(node, ast.Call) or node.args:
                return ()
            name = ast.unparse(node.func)
            try:
                arguments = {item.arg: ast.literal_eval(item.value) for item in node.keywords}
                call = normalized_tool_call({"name": name, "arguments": arguments})
            except (TypeError, ValueError):
                return ()
            if call is None or not context.declares(name):
                return ()
            calls.append(call)
        return tuple(calls)


class PythonTagParser:
    """Llama 3.x: ``<|python_tag|>{"name": ..., "parameters": ...}``."""

    openers = ("<|python_tag|>",)
    closers: tuple[str, ...] = ()

    def scan(
        self, text: str, context: ParseContext, *, final: bool
    ) -> Optional[ParsedBlock]:
        if not final:
            return None
        body = text[len(self.openers[0]) :]
        return ParsedBlock(
            len(text), parse_json_calls(body, context) or PythonicParser.parse(body, context)
        )


def parse_json_calls(text: str, context: ParseContext) -> tuple[dict[str, Any], ...]:
    """Parse an answer made only of JSON calls, optionally fenced or separated."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```[a-z_]*\s*|\s*```$", "", candidate, flags=re.I)
    values: list[Any] = []
    index = 0
    while index < len(candidate):
        try:
            value, index = _JSON.raw_decode(candidate, index)
        except json.JSONDecodeError:
            return ()
        values.extend(value if isinstance(value, list) else [value])
        while index < len(candidate) and candidate[index] in " \t\r\n;,":
            index += 1
    calls = []
    for value in values:
        # Ordinary JSON answers often have a "name" field; a call also has
        # arguments and names a tool that exists.
        function = value.get("function", value) if isinstance(value, dict) else None
        if not isinstance(function, dict) or not (
            "arguments" in function or "parameters" in function
        ):
            return ()
        call = normalized_tool_call(value)
        if call is None or not context.declares(call["function"]["name"]):
            return ()
        calls.append(call)
    return tuple(calls)


PARSERS: tuple[ToolCallParser, ...] = (
    HermesParser(),
    XMLFunctionParser(),
    GemmaParser(),
    InvokeParser(),
    MistralParser(),
    HarmonyParser(),
    PythonicParser(),
    PythonTagParser(),
)
_OPENERS: tuple[tuple[str, ToolCallParser], ...] = tuple(
    sorted(
        ((opener, parser) for parser in PARSERS for opener in parser.openers),
        key=lambda item: -len(item[0]),
    )
)
# Delimiters that frame a message but carry no content of their own.
CONTROL_MARKERS = (
    "<|start|>",
    "<|message|>",
    "<|end|>",
    "<|call|>",
    "<|return|>",
    "<|channel|>",
    "<|constrain|>",
    "<|eom|>",
    "<|eot|>",
    "<|eom_id|>",
    "<|eot_id|>",
    "<|tool_response>",
    "<|tool_response|>",
    "<tool_call|>",
    "<turn|>",
    "<end_turn|>",
)
_ROLE_HEADER = re.compile(
    rf"(?:<\|start\|>)?\s*(?:assistant\b)?\s*(?:to\s*=\s*(?P<recipient>{TOOL_NAME}))?\s*"
    r"(?:<\|channel\|>\s*\w+)?\s*<\|message\|>",
    re.I,
)
# Every prefix of "assistant to=name<|message|>" and "to=name<|channel|>...".
_PARTIAL_ROLE = re.compile(
    r"(?:a|as|ass|assi|assis|assist|assista|assistan|assistant\s*)?"
    r"(?:(?<!\S)(?:t|to\s*|to\s*=\s*[\w.-]*\s*(?:<.*)?))?",
    re.S,
)
_BARE_RECIPIENT = re.compile(rf"\s*(?:assistant\s+)?to\s*=\s*{TOOL_NAME}\s*", re.I)
_TRAILING_FENCE = re.compile(r"```(?:json|tool_call|tool_code)?[ \t]*\n(?P<body>.*?)```\s*$", re.S | re.I)
_PARTIAL_PYTHONIC = re.compile(rf"\[\s*(?:{TOOL_NAME})?$")
_PYTHONIC = re.compile(rf"\[\s*(?P<name>{TOOL_NAME})\s*\(")


class ToolAwareTextStream:
    """Split generated text into visible prose and complete tool calls.

    Text is consumed once. Prose is emitted as soon as it cannot be the start of
    a protocol block; a block is held until its parser accepts or rejects it.
    """

    def __init__(
        self,
        emit: Callable[[str], None],
        emit_tool: Optional[Callable[[dict[str, Any]], None]] = None,
        *,
        tools: Optional[Iterable[Mapping[str, Any]]] = None,
    ) -> None:
        self.emit = emit
        self.emit_tool = emit_tool
        self.context = ParseContext.from_tools(tools)
        self.calls: list[dict[str, Any]] = []
        self._parts: list[str] = []
        self._pending = ""
        self._space = ""
        self._initial = True
        self._deferred: list[str] = []
        self._parser: Optional[ToolCallParser] = None
        self._closer_from = 0
        self._closer_seen = False

    @property
    def visible(self) -> str:
        return "".join(self._parts)

    def feed(self, text: str) -> None:
        if not text:
            return
        if self._deferred:
            self._deferred.append(text)
            return
        self._pending += text
        self._run(final=False)

    def finish(self) -> None:
        """Resolve held text once generation has ended."""
        if self._deferred:
            text = "".join(self._deferred)
            self._deferred = []
            calls = parse_json_calls(text, self.context) or PythonicParser.parse(
                text, self.context
            )
            if calls:
                self._accept(calls)
                return
            self._initial = False
            self._pending = text
        self._run(final=True)
        if not self.calls and self.context.tools:
            # Local models often announce a call and then fence it.
            fence = _TRAILING_FENCE.search(self.visible)
            if fence is not None:
                self._accept(parse_json_calls(fence.group("body"), self.context))

    def remaining_calls(self, final: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        emitted = [_call_key(call) for call in self.calls]
        remaining = []
        for call in final:
            key = _call_key(call)
            if key in emitted:
                emitted.remove(key)
            else:
                remaining.append(call)
        return remaining

    def _accept(self, calls: Iterable[dict[str, Any]]) -> None:
        for call in calls:
            self.calls.append(call)
            if self.emit_tool is not None:
                self.emit_tool(call)

    def _prose(self, text: str) -> None:
        text = self._space + text
        if not self._parts:
            text = text.lstrip()
        ready = text.rstrip()
        self._space = text[len(ready) :]
        if ready:
            self._parts.append(ready)
            self.emit(ready)

    def _run(self, *, final: bool) -> None:
        while self._pending:
            if self._parser is not None:
                if not self._scan_block(final=final):
                    return
                continue
            if self._initial:
                if not self._scan_start(final=final):
                    return
            elif not self._scan_prose(final=final):
                return

    def _open(self, parser: ToolCallParser) -> None:
        self._parser = parser
        self._closer_from = 0
        self._closer_seen = False

    def _scan_block(self, *, final: bool) -> bool:
        parser = self._parser
        if not final and not self._closer_seen:
            # Reparsing a long argument for every token would be quadratic.
            if not parser.closers:
                return False
            window = self._pending[self._closer_from :].lower()
            longest = max(map(len, parser.closers))
            self._closer_from = max(1, len(self._pending) - longest)
            if not any(closer in window for closer in parser.closers):
                return False
            self._closer_seen = True
        block = parser.scan(self._pending, self.context, final=final)
        if block is None:
            return False
        raw, self._pending = self._pending[: block.end], self._pending[block.end :]
        self._parser = None
        if block.calls:
            self._accept(block.calls)
        else:
            self._prose(raw)
        return True

    def _scan_start(self, *, final: bool) -> bool:
        """Resolve forms that are only meaningful at the start of a message."""
        self._pending = self._pending.lstrip()
        if not self._pending:
            return False
        lower = self._pending.lower()
        if lower[0] == "[" and not final and "[tool_calls]".startswith(lower):
            return False
        if not lower.startswith("[tool_calls]") and lower[0] in "{[`":
            decision = self._json_candidate(lower, final=final)
            if decision is None:
                return False
            if decision:
                self._deferred, self._pending = [self._pending], ""
                if final:
                    self.finish()
                return False
        if lower[0] in "at":
            for opener in ("assistant to=functions.", "to=functions."):
                if lower.startswith(opener):
                    self._initial = False
                    self._open(_HARMONY)
                    return True
            header = _ROLE_HEADER.match(self._pending)
            if header is not None:
                self._consume_header(header)
                return True
            if (
                not final
                and len(lower) < MAX_HEADER_CHARS
                and _PARTIAL_ROLE.fullmatch(lower)
            ):
                return False
            if final and (bare := _BARE_RECIPIENT.fullmatch(self._pending)):
                self._pending = self._pending[bare.end() :]
                return False
        self._initial = False
        return True

    def _json_candidate(self, lower: str, *, final: bool) -> Optional[bool]:
        """Whether an answer may be bare JSON calls. None means wait for more."""
        if lower[0] == "{":
            return True
        if lower[0] == "[":
            if re.match(r"\[\s*\{", lower):
                return True
            named = _PYTHONIC.match(self._pending)
            if named is not None:
                return bool(self.context.tools) and named.group("name") in self.context.tools
            waiting = _PARTIAL_PYTHONIC.match(self._pending) is not None
            return None if waiting and not final else False
        if "```".startswith(lower):
            return False if final else None
        if not lower.startswith("```"):
            return False
        # Ordinary fenced source code streams as soon as its language is known.
        if "\n" not in lower:
            return False if final else None
        language, body = lower[3:].split("\n", 1)
        if not language.strip() and not body.strip():
            return False if final else None
        return language.strip() == "json" or (
            not language.strip() and body.lstrip().startswith(("{", "["))
        )

    def _consume_header(self, header: re.Match[str]) -> None:
        recipient = header.group("recipient") or ""
        self.context = ParseContext(
            self.context.tools, "" if recipient.lower() == "user" else recipient
        )
        self._pending = self._pending[header.end() :]
        self._initial = not self._parts

    def _scan_prose(self, *, final: bool) -> bool:
        """Emit prose up to the next protocol marker. False means wait."""
        text = self._pending
        lower = text.lower()
        index = 0
        while True:
            candidates = [at for at in (lower.find("<", index), lower.find("[", index)) if at >= 0]
            if not candidates:
                self._pending = ""
                self._prose(text)
                return True
            index = min(candidates)
            rest = lower[index:]
            parser = next((item for opener, item in _OPENERS if rest.startswith(opener)), None)
            marker = next((item for item in CONTROL_MARKERS if rest.startswith(item)), None)
            waiting = not final and any(
                item.startswith(rest)
                for item in (*(opener for opener, _ in _OPENERS), *CONTROL_MARKERS)
            )
            if parser is None and marker is None and not waiting:
                index += 1
                continue
            self._pending = text[index:]
            if index:
                self._prose(text[:index])
            if parser is not None:
                self._open(parser)
                return True
            if waiting:
                return False
            return self._skip_marker(marker, rest, final=final)

    def _skip_marker(self, marker: str, rest: str, *, final: bool) -> bool:
        if marker in {"<|start|>", "<|channel|>"}:
            header = _ROLE_HEADER.match(self._pending)
            if header is not None:
                self._consume_header(header)
                return True
            role = rest[len(marker) :]
            expected = marker == "<|channel|>" or (
                "assistant".startswith(role) or role.startswith("assistant")
            )
            if expected and not final and len(rest) < MAX_HEADER_CHARS:
                return False
        self._pending = self._pending[len(marker) :]
        return True


_HARMONY = next(parser for parser in PARSERS if isinstance(parser, HarmonyParser))


def _call_key(call: Mapping[str, Any]) -> tuple[str, str]:
    function = call.get("function") or {}
    arguments = function.get("arguments") or "{}"
    try:
        arguments = json.dumps(json.loads(arguments), sort_keys=True)
    except (TypeError, ValueError):
        pass
    return str(function.get("name") or ""), str(arguments)


def extract_tool_calls(
    text: str, tools: Optional[Iterable[Mapping[str, Any]]] = None
) -> tuple[str, list[dict[str, Any]]]:
    """Separate a complete generation into visible text and tool calls."""
    stream = ToolAwareTextStream(lambda _: None, tools=tools)
    stream.feed(str(text or ""))
    stream.finish()
    return stream.visible, stream.calls
