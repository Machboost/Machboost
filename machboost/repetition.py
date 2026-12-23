"""Notice a model that repeats itself without end.

A small or heavily compressed model can fall into a loop while it thinks. Nothing else
stops it when no output limit is set, and it would run until its context is full.
"""

from __future__ import annotations

WINDOW_CHARS = 4_000
MIN_REPEATED_CHARS = 1_200
MIN_REPEATS = 6
CHECK_EVERY_CHARS = 400


class RepetitionGuard:
    """Feed it text as it arrives. It reports once the end is one block over and over."""

    def __init__(self) -> None:
        self._tail = ""
        self._unchecked = 0

    def feed(self, text: str) -> bool:
        self._tail = (self._tail + text)[-WINDOW_CHARS:]
        self._unchecked += len(text)
        if self._unchecked < CHECK_EVERY_CHARS:
            return False
        self._unchecked = 0
        return is_looping(self._tail)


def is_looping(text: str) -> bool:
    for period in range(1, len(text) // MIN_REPEATS + 1):
        span = max(MIN_REPEATED_CHARS, period * MIN_REPEATS)
        if span > len(text):
            continue
        end = text[-span:]
        if end[period:] == end[:-period]:
            # A table border or a run of spaces is not a loop.
            return len(set(end[:period].split())) > 1
    return False
