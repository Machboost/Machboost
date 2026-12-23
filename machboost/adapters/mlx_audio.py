from __future__ import annotations

from pathlib import Path
from typing import Any, Callable


# Long recordings are read in parts, which bounds memory and lets a request be cancelled.
CHUNK_SECONDS = 60.0
OVERLAP_SECONDS = 5.0
FULL_SCALE = 32768.0


class MLXAudioTranscriber:
    """A speech-to-text model. It returns text and has no way to act on what it hears."""

    def __init__(self, model: Any) -> None:
        self._model = model

    @classmethod
    def from_pretrained(cls, path: Path) -> "MLXAudioTranscriber":
        from mlx_audio.stt.utils import load

        # A path, never a name, so that loading cannot reach the network.
        return cls(load(Path(path)))

    def transcribe(self, samples: bytes, *, check: Callable[[], None]) -> str:
        """Turn 16-bit samples into text, calling ``check`` between parts so it can raise."""
        import mlx.core as mx
        import numpy as np

        check()
        result = self._model.generate(
            mx.array(np.frombuffer(samples, dtype="<i2").astype(np.float32) / FULL_SCALE),
            chunk_duration=CHUNK_SECONDS,
            overlap_duration=OVERLAP_SECONDS,
            chunk_callback=lambda *_progress: check(),
        )
        return str(result.text).strip()
