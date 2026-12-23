"""Requests for images, and the process that makes them."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional, Protocol, Sequence

from .image_rules import ImageRefused
from .scheduler import RequestAdmissionError

# Everything the worker may inherit. It gets no keys or tokens.
WORKER_ENVIRONMENT = ("HOME", "LANG", "LC_ALL", "PATH", "PYTHONHOME", "PYTHONPATH", "TMPDIR", "USER")
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONSAFEPATH": "1"}
POLL_SECONDS = 0.1
SHAPES = {"square": (1024, 1024), "wide": (1216, 832), "tall": (832, 1216)}
MAX_SEED = 2**32 - 1


@dataclass(frozen=True)
class ImageLimits:
    max_prompt_chars: int = 2_000
    min_side: int = 256
    max_side: int = 1_536
    max_pixels: int = 1_536 * 1_024
    # Sizes have to be multiples of this.
    side_step: int = 16
    max_count: int = 4
    max_steps: int = 12


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    width: int = SHAPES["square"][0]
    height: int = SHAPES["square"][1]
    count: int = 1
    # None leaves both to the server.
    steps: Optional[int] = None
    seed: Optional[int] = None

    def checked(self, limits: ImageLimits) -> ImageRequest:
        """Return the request if it is within the limits, or say what is not."""
        prompt = " ".join(self.prompt.split()) if isinstance(self.prompt, str) else ""
        if not prompt:
            raise ValueError("prompt is required")
        if len(prompt) > limits.max_prompt_chars:
            raise ValueError(f"prompt cannot exceed {limits.max_prompt_chars} characters")
        for name, value in (("width", self.width), ("height", self.height)):
            if _whole(name, value) % limits.side_step:
                raise ValueError(f"{name} must be a multiple of {limits.side_step}")
            if not limits.min_side <= value <= limits.max_side:
                raise ValueError(f"{name} must be from {limits.min_side} to {limits.max_side}")
        if self.width * self.height > limits.max_pixels:
            raise ValueError(f"an image cannot have more than {limits.max_pixels} pixels")
        if not 1 <= _whole("n", self.count) <= limits.max_count:
            raise ValueError(f"n must be from 1 to {limits.max_count}")
        if self.steps is not None and not 1 <= _whole("steps", self.steps) <= limits.max_steps:
            raise ValueError(f"steps must be from 1 to {limits.max_steps}")
        if self.seed is not None and not 0 <= _whole("seed", self.seed) <= MAX_SEED:
            raise ValueError(f"seed must be from 0 to {MAX_SEED}")
        return ImageRequest(prompt, self.width, self.height, self.count, self.steps, self.seed)


def _whole(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number")
    return value


def parse_size(value: Any) -> tuple[int, int]:
    """Read a shape such as "wide", or a size such as "1024x768"."""
    text = str(value or "").strip().lower()
    if text in ("", "auto"):
        return SHAPES["square"]
    if text in SHAPES:
        return SHAPES[text]
    found = re.fullmatch(r"(\d{2,5})x(\d{2,5})", text)
    if found is None:
        raise ValueError(f"size must be like 1024x1024, or one of: {', '.join(SHAPES)}")
    return int(found[1]), int(found[2])


class ImageStopped(RequestAdmissionError):
    """The picture was cancelled before it was finished."""

    def __init__(self) -> None:
        super().__init__("the picture was cancelled", reason="request_cancelled")


class ImageEngine(Protocol):
    def make(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        steps: int,
        seed: int,
        on_step: Callable[[int], None],
        cancel_event: threading.Event,
    ) -> bytes:
        """Return one finished PNG."""

    @property
    def alive(self) -> bool: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class EngineTimeouts:
    load_seconds: float = 180.0
    # One step at the largest size, on a slow and busy Mac.
    step_seconds: float = 180.0
    stop_seconds: float = 20.0
    close_seconds: float = 3.0


class MfluxProcess:
    """Runs the model in a separate process, one picture at a time."""

    def __init__(
        self,
        folder: Path | str,
        *,
        command: Optional[Sequence[str]] = None,
        timeouts: EngineTimeouts = EngineTimeouts(),
    ) -> None:
        self.timeouts = timeouts
        self._answers: queue.Queue[Optional[dict[str, Any]]] = queue.Queue()
        self._number = 0
        self._lock = threading.Lock()
        self._process = subprocess.Popen(
            list(command or (sys.executable, "-B", "-m", "machboost.image_worker", str(folder))),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=worker_environment(),
            text=True,
            encoding="utf-8",
            start_new_session=True,
        )
        threading.Thread(target=self._listen, name="machboost-images", daemon=True).start()
        try:
            ready = self._answer(time.monotonic() + timeouts.load_seconds)
            if "error" in ready:
                raise RuntimeError(f"the image model could not be loaded: {ready['error']}")
        except BaseException:
            self.close()
            raise

    def make(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        steps: int,
        seed: int,
        on_step: Callable[[int], None],
        cancel_event: threading.Event,
    ) -> bytes:
        with self._lock:
            self._number += 1
            number = self._number
            self._send(
                id=number, prompt=prompt, width=width, height=height, steps=steps, seed=seed
            )
            try:
                return self._wait(number, on_step, cancel_event)
            except BaseException:
                # Whoever asked is gone, so nothing may keep working on it.
                if self.alive:
                    self._send(stop=number)
                raise

    def _wait(
        self, number: int, on_step: Callable[[int], None], cancel_event: threading.Event
    ) -> bytes:
        deadline = time.monotonic() + self.timeouts.step_seconds
        stopping = False
        while True:
            if cancel_event.is_set() and not stopping:
                stopping = True
                self._send(stop=number)
                deadline = time.monotonic() + self.timeouts.stop_seconds
            try:
                answer = self._answers.get(timeout=POLL_SECONDS)
            except queue.Empty:
                if time.monotonic() < deadline:
                    continue
                # Ending the process is the only way to take the memory back.
                self.close()
                if stopping:
                    raise ImageStopped from None
                raise RuntimeError("the image model stopped answering") from None
            if answer is None:
                self._gone()
            if answer.get("id") != number:
                continue
            if "step" in answer:
                if not stopping:
                    deadline = time.monotonic() + self.timeouts.step_seconds
                    on_step(int(answer["step"]))
            elif "refused" in answer:
                raise ImageRefused(str(answer["refused"]))
            elif answer.get("stopped") or stopping:
                raise ImageStopped
            elif "error" in answer:
                raise RuntimeError(f"the picture could not be made: {answer['error']}")
            else:
                return base64.b64decode(answer["image"], validate=True)

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    def close(self) -> None:
        process = self._process
        if process.poll() is None:
            process.kill()
        try:
            process.wait(self.timeouts.close_seconds)
        except subprocess.TimeoutExpired:
            pass
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass

    def _send(self, **values: Any) -> None:
        try:
            self._process.stdin.write(json.dumps(values) + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            self._gone()

    def _gone(self) -> None:
        self.close()
        raise RuntimeError(
            "the image model stopped unexpectedly, which usually means that this Mac ran out of memory"
        )

    def _answer(self, deadline: float) -> dict[str, Any]:
        try:
            answer = self._answers.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise RuntimeError("the image model took too long to load") from None
        if answer is None:
            self._gone()
        return answer

    def _listen(self) -> None:
        with self._process.stdout as answers:
            for line in answers:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict):
                    self._answers.put(message)
        self._answers.put(None)


def worker_environment() -> dict[str, str]:
    kept = {name: os.environ[name] for name in WORKER_ENVIRONMENT if name in os.environ}
    return {**kept, **OFFLINE}
