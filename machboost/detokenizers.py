"""Hand out text decoders for streamed tokens without rebuilding their vocabulary table."""

from __future__ import annotations

import copy
from operator import attrgetter
import threading
from typing import Any, Callable, Protocol
import weakref


class DetokenizerSource(Protocol):
    """Gives each reply a text decoder of its own."""

    def new(self, tokenizer: Any, build: Callable[[Any], Any]) -> Any: ...


class SharedVocabularySource:
    """Build a tokenizer's decoder once, and copy it for every reply.

    mlx-lm builds a table of the whole vocabulary each time it is asked for a decoder.
    That takes 40 to 100 ms and holds Python's lock, so requests that arrive together
    wait for each other. The table is only read, so copies can share it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._originals: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()

    def new(self, tokenizer: Any, build: Callable[[Any], Any]) -> Any:
        try:
            with self._lock:
                original = self._originals.get(tokenizer)
                if original is None:
                    original = build(tokenizer)
                    self._originals[tokenizer] = original
        except TypeError:
            # This tokenizer cannot be a weak key, so it is asked every time.
            original = build(tokenizer)
        detokenizer = copy.copy(original)
        # Replaces the reply's own state, so that copies never share it.
        detokenizer.reset()
        return detokenizer


_SOURCE: DetokenizerSource = SharedVocabularySource()


def new_detokenizer(
    tokenizer: Any, build: Callable[[Any], Any] = attrgetter("detokenizer")
) -> Any:
    """Return a fresh decoder. Raises AttributeError if the tokenizer has none."""
    return _SOURCE.new(tokenizer, build)
