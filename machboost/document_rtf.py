"""Read the text of an RTF file, with its table rows. Nothing it links to is opened."""

from __future__ import annotations

import re


TOKENS = re.compile(
    rb"\\([a-zA-Z]{1,32})(-?\d{1,10})?[ ]?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|[\r\n]+|([^\\{}\r\n]+)"
)
# Groups that describe the document instead of being a part of its text.
SKIPPED = {
    b"fonttbl", b"colortbl", b"stylesheet", b"info", b"pict", b"object", b"fldinst", b"header",
    b"headerl", b"headerr", b"headerf", b"footer", b"footerl", b"footerr", b"footerf", b"listtable",
    b"listoverridetable", b"generator", b"themedata", b"datastore", b"filetbl", b"revtbl", b"template",
}
SYMBOLS = {
    b"par": "\n", b"line": "\n", b"sect": "\n", b"page": "\n", b"tab": "\t", b"emdash": "\u2014",
    b"endash": "\u2013", b"bullet": "\u2022", b"lquote": "\u2018", b"rquote": "\u2019",
    b"ldblquote": "\u201c", b"rdblquote": "\u201d", b"emspace": " ", b"enspace": " ",
}
ESCAPED = {b"~": " ", b"_": "-", b"\\": "\\", b"{": "{", b"}": "}", b"\r": "\n", b"\n": "\n"}
CELL, ROW = "\x1e", "\x1f"
CODE_PAGES = {b"mac": "mac_roman", b"pc": "cp437", b"pca": "cp850"}
# Fonts name the character set of their text by number.
FONT_CHARSETS = {
    0: "cp1252", 77: "mac_roman", 128: "cp932", 129: "cp949", 134: "gbk", 136: "cp950", 161: "cp1253",
    162: "cp1254", 163: "cp1258", 177: "cp1255", 178: "cp1256", 186: "cp1257", 204: "cp1251",
    222: "cp874", 238: "cp1250",
}


def rtf_text(data: bytes) -> str:
    """Return paragraphs on lines of their own, and table rows between bars."""
    if not data.lstrip().startswith(b"{\\rtf"):
        raise ValueError("not an RTF file")
    parts: list[str] = []
    pending = bytearray()
    charsets: dict[int, str] = {}
    default = codec = "cp1252"
    # Hidden text is left out: a reader does not see it, and instructions hide well there.
    skipping = hidden = in_fonts = False
    fallback, passed, font = 1, 0, 0
    stack: list[tuple[bool, bool, bool, int, int, str]] = []
    position = 0

    def flush() -> None:
        if pending:
            parts.append(pending.decode(codec, errors="replace"))
            pending.clear()

    while match := TOKENS.match(data, position):
        position = match.end()
        word, number, byte, symbol, brace, plain = match.groups()
        if brace == b"{":
            flush()
            stack.append((skipping, hidden, in_fonts, fallback, font, codec))
        elif brace == b"}":
            flush()
            if not stack:
                break
            skipping, hidden, in_fonts, fallback, font, codec = stack.pop()
        elif word:
            value = int(number) if number else None
            if word == b"bin":
                position += max(0, value or 0)
            elif word == b"fonttbl":
                in_fonts = skipping = True
            elif word in SKIPPED:
                skipping = True
            elif word == b"f" and value is not None:
                flush()
                font = value
                codec = charsets.get(font, default)
            elif word == b"fcharset" and in_fonts:
                charsets[font] = FONT_CHARSETS.get(value or 0, default)
            elif word == b"ansicpg" and value:
                default = codec = _known(f"cp{value}")
            elif word in CODE_PAGES:
                default = codec = CODE_PAGES[word]
            elif word == b"uc":
                fallback = max(0, value or 0)
            elif word == b"v":
                hidden = value != 0
            elif word == b"plain":
                hidden = False
            elif skipping or hidden:
                continue
            elif word == b"u" and value is not None:
                flush()
                parts.append(chr(value % 0x10000))
                passed = fallback
            elif word in {b"cell", b"nestcell"}:
                flush()
                parts.append(CELL)
            elif word in {b"row", b"nestrow"}:
                flush()
                parts.append(ROW)
            elif word in SYMBOLS:
                flush()
                parts.append(SYMBOLS[word])
        elif symbol == b"*":
            skipping = True
        elif skipping or hidden:
            continue
        elif byte:
            if passed:
                passed -= 1
            else:
                pending.append(int(byte, 16))
        elif symbol:
            flush()
            parts.append(ESCAPED.get(symbol, ""))
        elif plain:
            pending += plain[passed:]
            passed = max(0, passed - len(plain))
    flush()
    # Characters outside the first plane are written as two halves.
    text = "".join(parts).encode("utf-16-le", errors="surrogatepass").decode("utf-16-le", errors="replace")
    return _rows(text)


def _known(codec: str) -> str:
    try:
        "".encode(codec)
    except LookupError:
        return "cp1252"
    return codec


def _rows(text: str) -> str:
    lines: list[str] = []
    pieces = text.split(ROW)
    for piece in pieces[:-1]:
        cells = piece.split(CELL)
        # Paragraphs before the table came since the last row ended.
        before, _, first = cells[0].rpartition("\n") if len(cells) > 1 else (piece, "", "")
        lines.extend(_paragraphs(before))
        if len(cells) > 1:
            row = [first, *cells[1:-1]]
            lines.append("| " + " | ".join(" ".join(cell.split()) for cell in row) + " |")
    lines.extend(_paragraphs(pieces[-1].replace(CELL, "\n")))
    return "\n".join(lines)


def _paragraphs(text: str) -> list[str]:
    return [" ".join(line.split()) for line in text.split("\n") if line.strip()]
