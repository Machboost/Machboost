"""Read the text in a picture with the text recognition built into macOS.

Used only by the document worker process, and only for scanned pages. Python cannot call
Vision without a bridge to Objective-C; this one is limited to the messages below, each
with its types written out. PDFKit is not used, because it calls AppKit, which expects a
window server and ends the process without one.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import CFUNCTYPE, POINTER, c_bool, c_char_p, c_double, c_uint64, c_void_p
from typing import Any, Iterator, Optional

if __package__:
    from .document_layout import Piece, page_text
else:
    from document_layout import Piece, page_text


class RecognitionUnavailable(ValueError):
    """macOS has not built its text recognition models yet, or cannot."""


class Rect(ctypes.Structure):
    _fields_ = [("x", c_double), ("y", c_double), ("width", c_double), ("height", c_double)]


# selector: result, arguments
MESSAGES: dict[str, tuple[Any, ...]] = {
    "alloc": (c_void_p,),
    "init": (c_void_p,),
    "release": (None,),
    "count": (c_uint64,),
    "string": (c_void_p,),
    "UTF8String": (c_char_p,),
    "results": (c_void_p,),
    "firstObject": (c_void_p,),
    "dictionary": (c_void_p,),
    "boundingBox": (Rect,),
    "topCandidates:": (c_void_p, c_uint64),
    "objectAtIndex:": (c_void_p, c_uint64),
    "arrayWithObject:": (c_void_p, c_void_p),
    "dataWithBytes:length:": (c_void_p, c_char_p, c_uint64),
    "initWithData:options:": (c_void_p, c_void_p, c_void_p),
    "performRequests:error:": (c_bool, c_void_p, POINTER(c_void_p)),
    "setRecognitionLanguages:": (None, c_void_p),
    "setAutomaticallyDetectsLanguage:": (None, c_bool),
    "supportedRecognitionLanguagesAndReturnError:": (c_void_p, POINTER(c_void_p)),
}


class TextRecognizer:
    def __init__(self) -> None:
        self._runtime = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        for name in ("Foundation", "Vision"):
            ctypes.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")
        self._runtime.objc_getClass.restype = c_void_p
        self._runtime.objc_getClass.argtypes = [c_char_p]
        self._runtime.sel_registerName.restype = c_void_p
        self._runtime.sel_registerName.argtypes = [c_char_p]
        self._runtime.objc_autoreleasePoolPush.restype = c_void_p
        self._runtime.objc_autoreleasePoolPush.argtypes = []
        self._runtime.objc_autoreleasePoolPop.restype = None
        self._runtime.objc_autoreleasePoolPop.argtypes = [c_void_p]
        send = ctypes.cast(self._runtime.objc_msgSend, c_void_p).value
        self._messages = {
            selector: (
                CFUNCTYPE(result, c_void_p, c_void_p, *types)(send),
                self._runtime.sel_registerName(selector.encode("ascii")),
            )
            for selector, (result, *types) in MESSAGES.items()
        }

    def read(self, image: bytes) -> str:
        with self._pool():
            return page_text(self._recognize(image))

    def prepare(self, image: bytes) -> None:
        """Let macOS build its models for every script it can read. Slow the first time."""
        with self._pool():
            request = self._new("VNRecognizeTextRequest")
            languages = self._send(request, "supportedRecognitionLanguagesAndReturnError:", None)
            for language in self._items(languages):
                self._recognize(image, language)
            self._recognize(image)
            self._send(request, "release")

    def _recognize(self, image: bytes, language: Optional[int] = None) -> list[Piece]:
        data = self._send(self._class("NSData"), "dataWithBytes:length:", image, len(image))
        options = self._send(self._class("NSDictionary"), "dictionary")
        handler = self._send(
            self._send(self._class("VNImageRequestHandler"), "alloc"), "initWithData:options:", data, options
        )
        request = self._new("VNRecognizeTextRequest")
        if not handler:
            raise RecognitionUnavailable
        try:
            if language:
                self._send(request, "setRecognitionLanguages:", self._list(language))
            else:
                self._send(request, "setAutomaticallyDetectsLanguage:", True)
            if not self._send(handler, "performRequests:error:", self._list(request), None):
                raise RecognitionUnavailable
            return [piece for item in self._items(self._send(request, "results")) for piece in self._piece(item)]
        finally:
            self._send(request, "release")
            self._send(handler, "release")

    def _piece(self, item: int) -> Iterator[Piece]:
        best = self._send(self._send(item, "topCandidates:", 1), "firstObject")
        encoded = self._send(self._send(best, "string"), "UTF8String") if best else None
        if encoded:
            box = self._send(item, "boundingBox")
            yield Piece(
                encoded.decode("utf-8", errors="replace"), box.x, box.x + box.width, box.y, box.y + box.height
            )

    def _items(self, values: Optional[int]) -> Iterator[int]:
        # Objective-C answers a message to nothing with zero.
        for index in range(self._send(values, "count")):
            yield self._send(values, "objectAtIndex:", index)

    def _list(self, value: int) -> int:
        return self._send(self._class("NSArray"), "arrayWithObject:", value)

    def _new(self, name: str) -> int:
        return self._send(self._send(self._class(name), "alloc"), "init")

    def _class(self, name: str) -> int:
        found = self._runtime.objc_getClass(name.encode("ascii"))
        if not found:
            raise RecognitionUnavailable
        return found

    def _send(self, target: Optional[int], selector: str, *arguments: Any) -> Any:
        function, number = self._messages[selector]
        return function(target, number, *arguments)

    @contextmanager
    def _pool(self) -> Iterator[None]:
        pool = self._runtime.objc_autoreleasePoolPush()
        try:
            yield
        finally:
            self._runtime.objc_autoreleasePoolPop(pool)
