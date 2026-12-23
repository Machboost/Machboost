"""Read PDF files with pdfium. Used only by the document worker process.

Scripts, forms, attachments, and links in the file are never looked at.
"""

from __future__ import annotations

from ctypes import byref, c_double
import struct
from typing import Iterator, Optional

import pypdfium2
import pypdfium2.raw as pdfium

if __package__:
    from .document_layout import CELL_GAP, Piece, page_text
else:
    from document_layout import CELL_GAP, Piece, page_text


# Pages with less text than this are looked at as pictures.
MIN_PAGE_CHARS = 8
POINTS_PER_INCH = 72.0
SCAN_DPI = 200.0
MAX_SCAN_EDGE = 4_000.0
BGR_BYTES = 3
SPACES = {0, 9, 10, 13, 32, 0xA0}
# pdfium's mark for a hyphen at the end of a line.
LINE_HYPHENS = {0x02, 0xAD, 0xFFFE}
LIGATURES = {0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "ffi", 0xFB04: "ffl"}


class LockedDocument(ValueError):
    """The file needs a password."""


class PDFFile:
    def __init__(self, data: bytes) -> None:
        try:
            self._document = pypdfium2.PdfDocument(data)
        except pypdfium2.PdfiumError as exc:
            if pdfium.FPDF_GetLastError() == pdfium.FPDF_ERR_PASSWORD or "password" in str(exc).lower():
                raise LockedDocument from exc
            raise ValueError("not a readable PDF") from exc
        self.page_count = len(self._document)

    def page_text(self, index: int) -> Optional[str]:
        """The page's text, or None if it shows something but holds no text."""
        page = self._page(index)
        if page is None:
            return "[this page is damaged]"
        content = page.get_textpage()
        try:
            text = page_text(list(_pieces(content.raw)))
            if len(text) >= MIN_PAGE_CHARS or pdfium.FPDFPage_CountObjects(page.raw) == 0:
                return text
            return None
        finally:
            content.close()
            page.close()

    def page_image(self, index: int) -> bytes:
        """Draw a page as a bitmap file."""
        page = self._page(index)
        if page is None:
            raise ValueError("it is damaged")
        width, height = page.get_size()
        if not (width > 0 and height > 0):
            raise ValueError("it has no size")
        scale = min(SCAN_DPI / POINTS_PER_INCH, MAX_SCAN_EDGE / max(width, height))
        bitmap = page.render(scale=scale, may_draw_forms=False, force_bitmap_format=pdfium.FPDFBitmap_BGR)
        try:
            return _bitmap_file(bytes(bitmap.buffer), bitmap.width, bitmap.height, bitmap.stride)
        finally:
            bitmap.close()
            page.close()

    def _page(self, index: int) -> Optional[pypdfium2.PdfPage]:
        try:
            return self._document[index]
        except pypdfium2.PdfiumError:
            return None


def _pieces(content: object) -> Iterator[Piece]:
    """Join letters to words, and words to pieces that end at a wide gap or a new line."""
    left, right, bottom, top = c_double(), c_double(), c_double(), c_double()
    edges = (byref(left), byref(right), byref(bottom), byref(top))
    letters: list[str] = []
    x0 = x1 = y0 = y1 = 0.0
    space = False
    for index in range(pdfium.FPDFText_CountChars(content)):
        code = pdfium.FPDFText_GetUnicode(content, index)
        if code in SPACES:
            space = True
            continue
        pdfium.FPDFText_GetCharBox(content, index, *edges)
        character = "-" if code in LINE_HYPHENS else LIGATURES.get(code) or _character(code)
        if letters:
            letter = (x1 - x0) / len(letters)
            gap = left.value - x1
            same_line = bottom.value < y1 and top.value > y0
            if not same_line or gap > CELL_GAP * letter or gap < -2 * CELL_GAP * letter:
                yield Piece("".join(letters), x0, x1, y0, y1)
                letters = []
        if not letters:
            x0, x1, y0, y1 = left.value, right.value, bottom.value, top.value
        elif space:
            letters.append(" ")
        letters.append(character)
        x1 = max(x1, right.value)
        y0, y1 = min(y0, bottom.value), max(y1, top.value)
        space = False
    if letters:
        yield Piece("".join(letters), x0, x1, y0, y1)


def _character(code: int) -> str:
    return "\ufffd" if code > 0x10FFFF or 0xD800 <= code < 0xE000 else chr(code)


def _bitmap_file(pixels: bytes, width: int, height: int, stride: int) -> bytes:
    """Wrap pixels in a BMP header. The format stores the lowest line first."""
    line = (width * BGR_BYTES + 3) // 4 * 4
    rows = b"".join(
        pixels[at * stride : at * stride + width * BGR_BYTES].ljust(line, b"\0")
        for at in range(height - 1, -1, -1)
    )
    start = 14 + 40
    return (
        struct.pack("<2sIHHI", b"BM", start + len(rows), 0, 0, start)
        + struct.pack("<IiiHHIIiiII", 40, width, height, 1, BGR_BYTES * 8, 0, len(rows), 0, 0, 0, 0)
        + rows
    )
