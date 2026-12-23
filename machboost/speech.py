"""Speech to text and text to speech, done entirely on this Mac.

Audio is untrusted input. It is decoded by a separate system tool with limits on
its size, length, and time, lives in a private temporary folder for that long,
and is never kept or logged. What was said is returned as text and nothing else.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from typing import Any, Callable, Iterator, Mapping, Optional, Protocol, Sequence

from .models import cached_repo_path


TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"
SPEECH_PATH = "/v1/audio/speech"
AUDIO_PATHS = {TRANSCRIPTIONS_PATH, SPEECH_PATH}

AUDIO_BACKEND = "mlx-audio"
TRANSCRIPTION_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
# OpenAI clients send these names; they mean "whichever model this server has".
TRANSCRIPTION_ALIASES = {
    "parakeet",
    "whisper-1",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
}
SYSTEM_VOICE_MODEL = "system-voice"
SPEECH_ALIASES = {"tts-1", "tts-1-hd", "gpt-4o-mini-tts"}
# Their voices do not exist here, so these mean the voice chosen in System Settings.
SPEECH_VOICE_ALIASES = {
    "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin",
    "nova", "onyx", "sage", "shimmer", "verse",
}

SAMPLE_RATE = 16_000
SAMPLE_BYTES = 2
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_FORM_BYTES = MAX_AUDIO_BYTES + 64 * 1024
MAX_FORM_PARTS = 16
MAX_PART_HEADER_BYTES = 8 * 1024
MAX_AUDIO_SECONDS = 30 * 60
MAX_SPEECH_CHARS = 4096
MIN_SPEED, MAX_SPEED = 0.25, 4.0
WORDS_PER_MINUTE = 175
DECODE_TIMEOUT = 60.0
SPEECH_TIMEOUT = 120.0
# Each of these is a process and holds a whole file in memory.
MAX_DECODERS = 2
MAX_SPEAKERS = 2
FILE_LIMIT_BLOCK = 512

DECODER = "/usr/bin/afconvert"
SPEAKER = "/usr/bin/say"
TRANSCRIPT_FORMATS = {"json", "text"}


class SpeechError(ValueError):
    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


class AudioDecoder(Protocol):
    def decode(self, audio: bytes) -> bytes:
        """Return mono 16-bit samples at ``SAMPLE_RATE``, or raise SpeechError."""


class SpeechSynthesizer(Protocol):
    def synthesize(self, text: str, *, voice: str, speed: float, kind: "AudioKind") -> bytes:
        """Speak the text into an audio file and return its contents."""


@dataclass(frozen=True)
class AudioKind:
    content_type: str
    suffix: str
    options: tuple[str, ...]


AUDIO_KINDS = {
    "wav": AudioKind("audio/wav", ".wav", ("--file-format=WAVE", "--data-format=LEI16@22050")),
    "aac": AudioKind("audio/aac", ".aac", ("--file-format=adts", "--data-format=aac")),
    "m4a": AudioKind("audio/mp4", ".m4a", ("--file-format=m4af", "--data-format=aac")),
    "flac": AudioKind("audio/flac", ".flac", ("--file-format=flac", "--data-format=flac")),
}


@dataclass(frozen=True)
class TranscriptionRequest:
    audio: bytes
    model: str
    response_format: str = "json"

    @classmethod
    def from_form(cls, fields: Mapping[str, bytes]) -> "TranscriptionRequest":
        audio = fields.get("file") or b""
        if not audio:
            raise SpeechError("file is required", "missing_file")
        if len(audio) > MAX_AUDIO_BYTES:
            raise SpeechError(
                f"audio exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MiB", "audio_too_large"
            )
        response_format = _text(fields, "response_format") or "json"
        if response_format not in TRANSCRIPT_FORMATS:
            raise SpeechError(
                "response_format must be one of: " + ", ".join(sorted(TRANSCRIPT_FORMATS)),
                "unsupported_format",
            )
        if _text(fields, "stream").lower() in {"true", "1"}:
            raise SpeechError("streamed transcriptions are not supported", "unsupported_option")
        # The model finds the language itself, so a language field changes nothing.
        return cls(audio, transcription_model(_text(fields, "model")), response_format)


@dataclass(frozen=True)
class SpeechRequest:
    text: str
    voice: str
    speed: float
    kind: AudioKind

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "SpeechRequest":
        model = str(payload.get("model") or SYSTEM_VOICE_MODEL)
        if model not in SPEECH_ALIASES | {SYSTEM_VOICE_MODEL}:
            raise SpeechError(
                f"unknown speech model: {model}; use {SYSTEM_VOICE_MODEL}", "model_not_found"
            )
        text = payload.get("input")
        if not isinstance(text, str) or not text.strip():
            raise SpeechError("input must be text", "missing_input")
        if len(text) > MAX_SPEECH_CHARS:
            raise SpeechError(f"input exceeds {MAX_SPEECH_CHARS} characters", "input_too_long")
        speed = payload.get("speed", 1.0)
        # The comparison also refuses NaN.
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not (
            MIN_SPEED <= speed <= MAX_SPEED
        ):
            raise SpeechError(f"speed must be from {MIN_SPEED} to {MAX_SPEED}", "invalid_speed")
        kind = AUDIO_KINDS.get(str(payload.get("response_format") or "wav"))
        if kind is None:
            raise SpeechError(
                "response_format must be one of: " + ", ".join(sorted(AUDIO_KINDS)),
                "unsupported_format",
            )
        if payload.get("stream_format") not in (None, "audio"):
            raise SpeechError("streamed events are not supported", "unsupported_option")
        return cls(text, str(payload.get("voice") or ""), float(speed), kind)


def transcription_model(name: str) -> str:
    """Only tested models load, because a config chooses which code interprets it."""
    if not name or name in TRANSCRIPTION_ALIASES or name == TRANSCRIPTION_MODEL:
        return TRANSCRIPTION_MODEL
    raise SpeechError(
        f"unknown transcription model: {name}; use {TRANSCRIPTION_MODEL}", "model_not_found"
    )


def require_downloaded(model: str) -> Path:
    """Speech never starts a download of gigabytes that nobody asked for."""
    path = cached_repo_path(model)
    if path is None:
        raise SpeechError(
            f"{model} is not downloaded; get it with: machboost pull {model}",
            "model_not_downloaded",
        )
    return path


def parse_form(body: bytes, content_type: str) -> dict[str, bytes]:
    """Read a multipart form. The first value wins if a name is repeated."""
    match = re.fullmatch(
        r'multipart/form-data\s*;.*?boundary=(?:"([^"\r\n]{1,70})"|([^\s;"]{1,70}))\s*(?:;.*)?',
        content_type.strip(),
        re.IGNORECASE,
    )
    if match is None:
        raise SpeechError("send audio as multipart/form-data", "invalid_form")
    boundary = b"\r\n--" + (match.group(1) or match.group(2)).encode("latin-1")
    parts = (b"\r\n" + body).split(boundary, MAX_FORM_PARTS + 1)
    if len(parts) < 3 or not parts[-1].startswith(b"--"):
        raise SpeechError("the form is incomplete or has too many parts", "invalid_form")
    fields: dict[str, bytes] = {}
    for part in parts[1:-1]:
        head, separator, value = part.partition(b"\r\n\r\n")
        if len(head) > MAX_PART_HEADER_BYTES:
            raise SpeechError("the form has a part that is not valid", "invalid_form")
        name = re.search(
            rb'^content-disposition:[^\r\n]*?[;\s]name="([^"\r\n]*)"', head, re.I | re.M
        )
        if not separator or name is None:
            raise SpeechError("the form has a part without a name", "invalid_form")
        fields.setdefault(name.group(1).decode("utf-8", "replace"), value)
    return fields


def _samples(audio: bytes) -> bytes:
    """The samples of a WAV file. Before Python 3.12, `wave` refuses some that macOS writes."""
    start = 12
    while len(audio) >= start + 8:
        size = int.from_bytes(audio[start + 4:start + 8], "little")
        if audio[start:start + 4] == b"data":
            return audio[start + 8:start + 8 + size]
        start += 8 + size + size % 2
    raise ValueError("the file holds no samples")


class SystemAudioDecoder:
    """Decode with macOS's own converter, so a hostile file cannot reach this process.

    It reads WAV, MP3, M4A, AAC, FLAC, Ogg, and Opus. The shell sets a limit on what it
    may write, because a few megabytes can otherwise decode to days of silence.
    """

    def __init__(
        self, *, max_seconds: float = MAX_AUDIO_SECONDS, timeout: float = DECODE_TIMEOUT
    ) -> None:
        self._max_seconds = max_seconds
        self._timeout = timeout
        self._slots = threading.BoundedSemaphore(MAX_DECODERS)

    def decode(self, audio: bytes) -> bytes:
        with _slot(self._slots, self._timeout):
            return self._decode(audio)

    def _decode(self, audio: bytes) -> bytes:
        with tempfile.TemporaryDirectory(prefix="machboost-audio-") as folder:
            source, decoded = Path(folder, "input"), Path(folder, "decoded.wav")
            source.write_bytes(audio)
            blocks = int(self._max_seconds * SAMPLE_RATE * SAMPLE_BYTES / FILE_LIMIT_BLOCK) + 16
            command = [
                "/bin/sh", "-c", f'ulimit -f {blocks}; exec "$@"', "decode",
                DECODER, "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1",
                str(source), str(decoded),
            ]
            result = _run(command, timeout=self._timeout, what="decode the audio")
            if result.returncode < 0 or result.returncode > 128:
                raise SpeechError(
                    f"audio is longer than {self._max_seconds / 60:g} minutes or damaged",
                    "audio_too_long",
                )
            if result.returncode != 0:
                raise SpeechError("this is not an audio file macOS can read", "invalid_audio")
            try:
                return _samples(decoded.read_bytes())
            except (OSError, ValueError) as exc:
                raise SpeechError("the audio could not be decoded", "invalid_audio") from exc


class SystemVoice:
    """Speak with the voices that come with macOS, which work offline."""

    def __init__(
        self, *, timeout: float = SPEECH_TIMEOUT, voices: Optional[Callable[[], set[str]]] = None
    ) -> None:
        self._timeout = timeout
        self._voices = voices or installed_voices
        self._slots = threading.BoundedSemaphore(MAX_SPEAKERS)

    def synthesize(self, text: str, *, voice: str, speed: float, kind: AudioKind) -> bytes:
        options = list(kind.options)
        if voice and voice.lower() not in SPEECH_VOICE_ALIASES:
            if voice not in self._voices():
                raise SpeechError(f"no voice named {voice} on this Mac", "voice_not_found")
            options.append(f"--voice={voice}")
        options.append(f"--rate={round(WORDS_PER_MINUTE * speed)}")
        with (
            _slot(self._slots, self._timeout),
            tempfile.TemporaryDirectory(prefix="machboost-speech-") as folder,
        ):
            output = Path(folder, "speech" + kind.suffix)
            # The text goes through standard input, where it cannot be an option
            # and other processes cannot read it.
            result = _run(
                [SPEAKER, *options, "-o", str(output), "-f", "-"],
                timeout=self._timeout,
                what="speak the text",
                input=plain_speech(text).encode("utf-8", "replace"),
            )
            if result.returncode != 0 or not output.exists():
                raise SpeechError("the text could not be spoken", "speech_failed")
            return output.read_bytes()


def plain_speech(text: str) -> str:
    """Remove what ``say`` would obey: [[slnc 9999999]] in a text pauses for hours."""
    text = re.sub(r"\[(?=\[)", "[ ", text)
    return "".join(char if char.isprintable() or char in "\n\t" else " " for char in text)


def installed_voices() -> set[str]:
    listing = _run([SPEAKER, "--voice=?"], timeout=DECODE_TIMEOUT, what="list the voices")
    return {
        match.group(1)
        for match in re.finditer(
            r"^(.+?)\s+[a-z]{2,3}_\w+\s+#", listing.stdout.decode("utf-8", "replace"), re.M
        )
    }


@contextmanager
def _slot(slots: threading.BoundedSemaphore, timeout: float) -> Iterator[None]:
    if not slots.acquire(timeout=timeout):
        raise SpeechError("too much audio is being processed at once", "busy")
    try:
        yield
    finally:
        slots.release()


def _run(
    command: Sequence[str], *, timeout: float, what: str, input: bytes = b""
) -> "subprocess.CompletedProcess[bytes]":
    try:
        return subprocess.run(
            command, input=input, capture_output=True, timeout=timeout, check=False,
            env={"PATH": os.defpath, "LANG": "en_US.UTF-8"},
        )
    except subprocess.TimeoutExpired as exc:
        raise SpeechError(f"it took too long to {what}", "timed_out") from exc
    except OSError as exc:
        raise SpeechError(f"this system cannot {what}", "not_supported") from exc


def _text(fields: Mapping[str, bytes], name: str) -> str:
    return fields.get(name, b"")[:256].decode("utf-8", "replace").strip()
