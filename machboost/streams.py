"""Recognize complete, failed, and truncated streams in each API protocol.

MachBoost ends a stream by closing the connection. A forwarder therefore has to
look for the protocol's final event to tell a finished answer from a dead host.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
import json
from typing import Any, Optional


class EventKind(Enum):
    # Sent before any answer text, so it is safe to discard and start again.
    PREAMBLE = "preamble"
    CONTENT = "content"
    ERROR = "error"
    TERMINAL = "terminal"


class StreamProtocol(ABC):
    separator: bytes
    content_type: str

    @abstractmethod
    def kind(self, event: bytes) -> EventKind: ...

    @abstractmethod
    def error_event(self, message: str, code: str) -> bytes: ...


class NDJSONProtocol(StreamProtocol):
    separator = b"\n"
    content_type = "application/x-ndjson"

    def kind(self, event: bytes) -> EventKind:
        row = _object(event)
        if row is None:
            return EventKind.PREAMBLE if not event.strip() else EventKind.CONTENT
        if row.get("error"):
            return EventKind.ERROR
        return EventKind.TERMINAL if row.get("done") else EventKind.CONTENT

    def error_event(self, message: str, code: str) -> bytes:
        return _encode({"error": message, "code": code, "done": True}) + b"\n"


class ServerSentEventProtocol(StreamProtocol):
    separator = b"\n\n"
    content_type = "text/event-stream"

    def kind(self, event: bytes) -> EventKind:
        data = _event_data(event)
        if not data:
            return EventKind.PREAMBLE
        return self.data_kind(data, _object(data))

    @abstractmethod
    def data_kind(self, data: bytes, payload: Optional[dict[str, Any]]) -> EventKind: ...


class OpenAICompletionsProtocol(ServerSentEventProtocol):
    def data_kind(self, data: bytes, payload: Optional[dict[str, Any]]) -> EventKind:
        if data == b"[DONE]":
            return EventKind.TERMINAL
        if payload is None:
            return EventKind.CONTENT
        if payload.get("error"):
            return EventKind.ERROR
        for choice in payload.get("choices") or ():
            delta = choice.get("delta") or {}
            if choice.get("finish_reason") or choice.get("text"):
                return EventKind.CONTENT
            if any(value for key, value in delta.items() if key != "role"):
                return EventKind.CONTENT
        return EventKind.CONTENT if payload.get("usage") else EventKind.PREAMBLE

    def error_event(self, message: str, code: str) -> bytes:
        error = {"message": message, "type": "upstream_error", "code": code}
        return b"data: " + _encode({"error": error}) + b"\n\n"


class ResponsesProtocol(ServerSentEventProtocol):
    _preamble = {
        "response.created",
        "response.queued",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
    }

    def data_kind(self, data: bytes, payload: Optional[dict[str, Any]]) -> EventKind:
        kind = str((payload or {}).get("type") or "")
        if kind in {"response.failed", "error"}:
            return EventKind.ERROR
        if kind in {"response.completed", "response.incomplete"}:
            return EventKind.TERMINAL
        return EventKind.PREAMBLE if kind in self._preamble else EventKind.CONTENT

    def error_event(self, message: str, code: str) -> bytes:
        error = {"code": code, "message": message}
        payload = {
            "type": "response.failed",
            "response": {"object": "response", "status": "failed", "error": error},
        }
        return b"event: response.failed\ndata: " + _encode(payload) + b"\n\n"


class AnthropicProtocol(ServerSentEventProtocol):
    _preamble = {"message_start", "content_block_start", "ping"}

    def data_kind(self, data: bytes, payload: Optional[dict[str, Any]]) -> EventKind:
        kind = str((payload or {}).get("type") or "")
        if kind == "error":
            return EventKind.ERROR
        if kind == "message_stop":
            return EventKind.TERMINAL
        return EventKind.PREAMBLE if kind in self._preamble else EventKind.CONTENT

    def error_event(self, message: str, code: str) -> bytes:
        payload = {"type": "error", "error": {"type": "api_error", "message": message}}
        return b"event: error\ndata: " + _encode(payload) + b"\n\n"


_PROTOCOLS: dict[str, type[StreamProtocol]] = {
    "/api/chat": NDJSONProtocol,
    "/api/generate": NDJSONProtocol,
    "/api/pull": NDJSONProtocol,
    "/v1/chat/completions": OpenAICompletionsProtocol,
    "/v1/completions": OpenAICompletionsProtocol,
    "/v1/responses": ResponsesProtocol,
    "/v1/responses/compact": ResponsesProtocol,
    "/v1/messages": AnthropicProtocol,
}


def stream_protocol(path: str, content_type: Optional[str]) -> Optional[StreamProtocol]:
    """Return the protocol for a streamed response, or None for other bodies."""
    protocol = _PROTOCOLS.get(path)
    media_type = str(content_type or "").partition(";")[0].strip().lower()
    if protocol is None or media_type != protocol.content_type:
        return None
    return protocol()


class StreamGuard:
    """Release whole events and track whether the answer has finished."""

    def __init__(self, protocol: StreamProtocol, *, hold_preamble: bool = False) -> None:
        self.protocol = protocol
        self.content_started = False
        self.finished = False
        self.failed = False
        self._holding = hold_preamble
        self._held = bytearray()
        self._partial = bytearray()

    def feed(self, data: bytes) -> bytes:
        """Return the bytes that can be sent now."""
        self._partial += data
        ready = bytearray()
        separator = self.protocol.separator
        while (end := self._partial.find(separator)) >= 0:
            event = bytes(self._partial[: end + len(separator)])
            del self._partial[: end + len(separator)]
            kind = self.protocol.kind(event)
            if kind is EventKind.CONTENT:
                self.content_started = True
            elif kind is EventKind.ERROR:
                self.finished = self.failed = True
            elif kind is EventKind.TERMINAL:
                self.finished = True
            if self._holding:
                self._held += event
                # Some protocols send a final marker even after an error.
                if kind is EventKind.CONTENT or (
                    kind is EventKind.TERMINAL and not self.failed
                ):
                    self._holding = False
                    ready += self._held
                    self._held.clear()
            else:
                ready += event
        return bytes(ready)

    def release(self) -> bytes:
        """Return everything still held back, such as an error with no answer."""
        self._holding = False
        held = bytes(self._held)
        self._held.clear()
        return held

    def interrupted(self, message: str) -> bytes:
        """Return a closing error. An unfinished partial event is dropped."""
        self._partial.clear()
        self.finished = self.failed = True
        return self.protocol.error_event(message, "stream_interrupted")


def _event_data(event: bytes) -> bytes:
    lines = [
        line[5:].strip() for line in event.splitlines() if line.startswith(b"data:")
    ]
    return b"\n".join(lines)


def _object(data: bytes) -> Optional[dict[str, Any]]:
    try:
        value = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _encode(value: dict[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")
