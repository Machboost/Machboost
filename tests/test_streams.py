from __future__ import annotations

import json
import unittest

from machboost.streams import EventKind, StreamGuard, stream_protocol


SSE = "text/event-stream; charset=utf-8"
NDJSON = "application/x-ndjson"


def sse(payload: object) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


class StreamProtocolTests(unittest.TestCase):
    def test_events_are_classified_for_each_protocol(self):
        preamble, content = EventKind.PREAMBLE, EventKind.CONTENT
        error, terminal = EventKind.ERROR, EventKind.TERMINAL
        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        text = {"choices": [{"delta": {"content": "a"}}]}
        tool = {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}
        cases = [
            ("/api/chat", NDJSON, b'{"message":{"content":"a"},"done":false}\n', content),
            ("/api/chat", NDJSON, b'{"done":true}\n', terminal),
            ("/api/generate", NDJSON, b'{"error":"x","done":true}\n', error),
            ("/v1/chat/completions", SSE, sse(role), preamble),
            ("/v1/chat/completions", SSE, sse(text), content),
            ("/v1/chat/completions", SSE, sse(tool), content),
            ("/v1/chat/completions", SSE, sse({"error": {"message": "x"}}), error),
            ("/v1/chat/completions", SSE, b"data: [DONE]\n\n", terminal),
            ("/v1/responses", SSE, sse({"type": "response.created"}), preamble),
            ("/v1/responses", SSE, sse({"type": "response.output_text.delta"}), content),
            ("/v1/responses", SSE, sse({"type": "response.failed"}), error),
            ("/v1/responses", SSE, sse({"type": "response.completed"}), terminal),
            ("/v1/messages", SSE, sse({"type": "message_start"}), preamble),
            ("/v1/messages", SSE, sse({"type": "content_block_delta"}), content),
            ("/v1/messages", SSE, sse({"type": "error"}), error),
            ("/v1/messages", SSE, sse({"type": "message_stop"}), terminal),
        ]
        for path, content_type, event, expected in cases:
            with self.subTest(path=path, event=event):
                self.assertIs(stream_protocol(path, content_type).kind(event), expected)

    def test_other_bodies_have_no_protocol(self):
        self.assertIsNone(stream_protocol("/v1/messages", "application/json"))
        self.assertIsNone(stream_protocol("/v1/models", SSE))

    def test_closing_errors_are_recognized_as_errors(self):
        for path, content_type in (
            ("/api/chat", NDJSON),
            ("/v1/chat/completions", SSE),
            ("/v1/responses", SSE),
            ("/v1/messages", SSE),
        ):
            with self.subTest(path=path):
                protocol = stream_protocol(path, content_type)
                self.assertIs(protocol.kind(protocol.error_event("m", "c")), EventKind.ERROR)


class StreamGuardTests(unittest.TestCase):
    def guard(self, **options):
        return StreamGuard(stream_protocol("/v1/chat/completions", SSE), **options)

    def test_events_are_released_whole_at_any_split(self):
        data = sse({"choices": [{"delta": {"content": "世界"}}]}) + b"data: [DONE]\n\n"
        guard = self.guard()
        released = [guard.feed(data[index : index + 1]) for index in range(len(data))]
        self.assertEqual(b"".join(released), data)
        self.assertTrue(all(item.endswith(b"\n\n") for item in released if item))
        self.assertTrue(guard.finished)

    def test_an_error_before_content_stays_held_despite_a_final_marker(self):
        guard = self.guard(hold_preamble=True)
        data = (
            sse({"choices": [{"delta": {"role": "assistant"}}]})
            + sse({"error": {"message": "x"}})
            + b"data: [DONE]\n\n"
        )
        self.assertEqual(guard.feed(data), b"")
        self.assertTrue(guard.failed)
        self.assertEqual(guard.release(), data)

    def test_an_interrupted_stream_drops_the_partial_event(self):
        guard = self.guard()
        guard.feed(b'data: {"choi')
        self.assertFalse(guard.finished)
        self.assertNotIn(b"choi", guard.interrupted("stopped"))


if __name__ == "__main__":
    unittest.main()
