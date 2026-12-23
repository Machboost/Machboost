"""Turn one document into readable text, in a process of its own.

``documents.py`` starts this file, hands it the document as standard input, and limits
what the process may do. A document is untrusted: nothing in it is run, and nothing it
points to is opened. Office files are read with the standard library, because they are
ZIP files of XML; only PDF files need a package.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import importlib
import io
import json
from pathlib import Path
import posixpath
import re
import resource
import sys
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Optional
from urllib.parse import unquote
from xml.etree.ElementTree import Element, TreeBuilder
from xml.parsers import expat
import zipfile
import zlib

if __package__:
    from .html_text import BLOCK_TAGS, _ReadableText, decode
else:
    # Last, so that no module of the package can stand in for one of Python's.
    sys.path.append(str(Path(__file__).parent))
    from html_text import BLOCK_TAGS, _ReadableText, decode


RELATIONSHIPS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
XML_CHUNK_BYTES = 64 * 1024
MAX_XML_DEPTH = 200
MAX_CSV_FIELD = 1_000_000
CSV_SAMPLE_CHARS = 8_192
CSV_DELIMITERS = ",;\t|"
MAX_LISTED_FORMULAS = 20
# A sheet this much emptier than its outline is written as single cells.
SPARSE_SHEET = 8
DATE_FORMATS = {*range(14, 23), *range(27, 37), 45, 46, 47, *range(50, 59)}
PERCENT_FORMATS = {9, 10}
SPLIT_HEADING_LEVEL = 2
# One line of text, for macOS to build its text recognition models with.
SAMPLE_PAGE = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 100]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>>>endobj
4 0 obj<</Length 43>>stream
BT /F 18 Tf 20 40 Td (Sample text 123) Tj ET
endstream endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
trailer<</Root 1 0 R>>
%%EOF"""
# Control characters, and tag characters that a reader cannot see.
UNREADABLE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\U000e0000-\U000e007f]")


class UnreadableDocument(ValueError):
    """The reason is shown to people and to models, after the file's name."""


@dataclass(frozen=True)
class WorkerLimits:
    max_chars: int
    max_pages: int
    max_scanned_pages: int
    max_cells: int
    max_archive_files: int
    max_unpacked_bytes: int


@dataclass
class Section:
    """One page, sheet, slide, chapter, or headed part."""

    number: int
    title: str = ""
    text: str = ""
    # Column names, repeated when only a part of a sheet is shown.
    header: str = ""
    scanned: bool = False


@dataclass
class Contents:
    kind: str
    unit: str
    sections: list[Section]
    notes: list[str] = field(default_factory=list)


class Budget:
    """Stop writing text before a small file can turn into gigabytes of it."""

    def __init__(self, chars: int) -> None:
        self.left = chars

    def spend(self, text: str) -> bool:
        self.left -= len(text) + 1
        return self.left >= 0


# MARK: XML and ZIP


def elements(stream: BinaryIO, tag: str) -> Iterator[Element]:
    """Yield each outermost element with this local name, without keeping the rest.

    Office files never declare a document type, and a declaration is how XML defines
    entities that grow without end or read other files, so it ends the reading.
    """
    done: list[Element] = []
    builder: Optional[TreeBuilder] = None
    depth = 0

    def start(name: str, attributes: dict[str, str]) -> None:
        nonlocal builder, depth
        local = name.rpartition(" ")[2]
        if builder is None:
            if local != tag:
                return
            builder, depth = TreeBuilder(), 0
        depth += 1
        if depth > MAX_XML_DEPTH:
            raise UnreadableDocument("is nested too deeply")
        builder.start(local, {_attribute(key): value for key, value in attributes.items()})

    def end(name: str) -> None:
        nonlocal builder, depth
        if builder is None:
            return
        builder.end(name.rpartition(" ")[2])
        depth -= 1
        if depth == 0:
            done.append(builder.close())
            builder = None

    def text(value: str) -> None:
        if builder is not None:
            builder.data(value)

    def refuse(*_: Any) -> None:
        raise UnreadableDocument("contains a document type declaration, which is not allowed")

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.buffer_text = True
    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler = text
    parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = refuse
    while True:
        chunk = stream.read(XML_CHUNK_BYTES)
        parser.Parse(chunk, not chunk)
        yield from done
        done.clear()
        if not chunk:
            return


def _attribute(name: str) -> str:
    namespace, _, local = name.rpartition(" ")
    # The only two attributes that share a local name on one element.
    return f"rel:{local}" if namespace == RELATIONSHIPS else local


class Package:
    """The files inside an Office document or a book. Nothing is written to disk."""

    def __init__(self, stream: BinaryIO, limits: WorkerLimits) -> None:
        if stream.read(len(OLE_MAGIC)) == OLE_MAGIC:
            raise UnreadableDocument("needs a password, or is in an older Office format")
        stream.seek(0)
        self._archive = zipfile.ZipFile(stream)
        entries = self._archive.infolist()
        if len(entries) > limits.max_archive_files:
            raise UnreadableDocument("contains too many files")
        # zipfile never returns more of an entry than the size declared here.
        if sum(entry.file_size for entry in entries) > limits.max_unpacked_bytes:
            raise UnreadableDocument("is too large once it is unpacked")
        if any(entry.flag_bits & 0x1 for entry in entries):
            raise UnreadableDocument("needs a password")
        self._names = {entry.filename for entry in entries}

    def has(self, name: str) -> bool:
        return name in self._names

    def read(self, name: str) -> bytes:
        self._require(name)
        return self._archive.read(name)

    def elements(self, name: str, tag: str) -> Iterator[Element]:
        self._require(name)
        with self._archive.open(name) as stream:
            yield from elements(stream, tag)

    def links(self, name: str) -> dict[str, tuple[str, str]]:
        """Map relationship ids to their type and the file inside the package."""
        folder, base = posixpath.split(name)
        source = f"{folder}/_rels/{base}.rels" if folder else f"_rels/{base}.rels"
        if not self.has(source):
            return {}
        return {
            item.get("Id", ""): (
                item.get("Type", "").rpartition("/")[2],
                _inside(folder, item.get("Target", "")),
            )
            for item in self.elements(source, "Relationship")
            if item.get("TargetMode") != "External"
        }

    def main_part(self) -> str:
        links = self.links("")
        return next((target for kind, target in links.values() if kind == "officeDocument"), "")

    def _require(self, name: str) -> None:
        if not self.has(name):
            raise UnreadableDocument("is damaged: a part of it is missing")


def _inside(folder: str, target: str) -> str:
    return posixpath.normpath(posixpath.join("/", folder, target)).lstrip("/")


# MARK: Word


class _WordText:
    def __init__(self, headings: dict[str, int]) -> None:
        self.headings = headings

    def lines(self, parent: Element) -> Iterator[tuple[int, str]]:
        """Yield each paragraph or table row with its heading level, or 0."""
        for item in parent:
            if item.tag == "p":
                level = self._level(item)
                text = self._paragraph(item)
                if text and not level and item.find("pPr/numPr") is not None:
                    text = f"- {text}"
                yield level, f"{'#' * level} {text}" if level and text else text
                for box in _descend(item, "txbxContent"):
                    yield from self.lines(box)
            elif item.tag == "tbl":
                yield 0, ""
                for row in _children(item, "tr"):
                    yield 0, _row(self._cell(cell) for cell in _children(row, "tc"))
                yield 0, ""
            elif item.tag in {"sdt", "sdtContent", "customXml", "ins", "smartTag"}:
                yield from self.lines(item)

    def _level(self, paragraph: Element) -> int:
        style = paragraph.find("pPr/pStyle")
        outline = paragraph.find("pPr/outlineLvl")
        if outline is not None and outline.get("val", "").isdigit():
            level = int(outline.get("val", "")) + 1
        else:
            level = self.headings.get(style.get("val", ""), 0) if style is not None else 0
        return level if level <= 6 else 0

    def _cell(self, cell: Element) -> str:
        return " ".join(text.strip("# ") for _, text in self.lines(cell) if text)

    def _paragraph(self, paragraph: Element) -> str:
        parts: list[str] = []

        def walk(node: Element) -> None:
            for item in node:
                if item.tag == "t":
                    parts.append(item.text or "")
                elif item.tag == "tab":
                    parts.append("\t")
                elif item.tag in {"br", "cr"}:
                    parts.append("\n")
                elif item.tag == "noBreakHyphen":
                    parts.append("-")
                elif item.tag in {"pPr", "rPr", "txbxContent", "Fallback", "del", "moveFrom"}:
                    continue
                elif item.tag == "r" and _is_on(item.find("rPr/vanish")):
                    # Text a reader cannot see is a common place to hide instructions.
                    continue
                else:
                    walk(item)

        walk(paragraph)
        return "".join(parts).strip()


def _is_on(flag: Optional[Element]) -> bool:
    return flag is not None and flag.get("val", "1") not in {"0", "false", "off"}


def _children(parent: Element, tag: str) -> Iterator[Element]:
    for item in parent:
        if item.tag == tag:
            yield item
        elif item.tag in {"sdt", "sdtContent", "customXml"}:
            yield from _children(item, tag)


def _descend(parent: Element, tag: str) -> Iterator[Element]:
    for item in parent:
        if item.tag == tag:
            yield item
        elif item.tag != "Fallback":
            yield from _descend(item, tag)


def read_word(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    package = Package(stream, limits)
    main = package.main_part()
    links = {kind: target for kind, target in package.links(main).values()}
    headings: dict[str, int] = {}
    if "styles" in links:
        for style in package.elements(links["styles"], "style"):
            name = style.find("name")
            match = re.fullmatch(r"heading (\d)", name.get("val", "").lower() if name is not None else "")
            if match or (name is not None and name.get("val", "").lower() == "title"):
                headings[style.get("styleId", "")] = int(match.group(1)) if match else 1
    reader = _WordText(headings)
    budget, notes = Budget(limits.max_chars), []
    parts: list[tuple[str, list[str]]] = [("", [])]
    for body in package.elements(main, "body"):
        for level, text in reader.lines(body):
            if not budget.spend(text):
                notes.append("The document is longer than the limit, so its end is missing.")
                break
            if 0 < level <= SPLIT_HEADING_LEVEL and text:
                parts.append((text.lstrip("# "), []))
            parts[-1][1].append(text)
    for kind, title, tag in (
        ("footnotes", "Footnotes", "footnote"),
        ("endnotes", "Endnotes", "endnote"),
        ("comments", "Comments", "comment"),
    ):
        if kind not in links or not package.has(links[kind]):
            continue
        lines = []
        for note in package.elements(links[kind], tag):
            text = " ".join(text for _, text in reader.lines(note) if text)
            who = f"{note.get('author')}: " if note.get("author") else ""
            if text and budget.spend(text):
                lines.append(f"[{note.get('id', '')}] {who}{text}")
        if lines:
            parts.append((title, lines))
    return Contents("Word document", "Section", _sections(parts), notes)


def _sections(parts: Iterable[tuple[str, list[str]]]) -> list[Section]:
    written = [(title, _tidy("\n".join(lines))) for title, lines in parts]
    kept = [(title, text) for title, text in written if text]
    return [Section(number, title, text) for number, (title, text) in enumerate(kept, 1)]


def _tidy(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _row(cells: Iterable[str]) -> str:
    return "| " + " | ".join(" ".join(cell.split()) for cell in cells) + " |"


# MARK: Excel


@dataclass(frozen=True)
class _Style:
    date: bool = False
    percent: bool = False


def read_workbook(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    package = Package(stream, limits)
    main = package.main_part()
    if main.endswith(".bin"):
        raise UnreadableDocument("is a binary workbook; save it as .xlsx to read it")
    links = package.links(main)
    by_kind = {kind: target for kind, target in links.values()}
    shared: list[str] = []
    if "sharedStrings" in by_kind and package.has(by_kind["sharedStrings"]):
        shared = [_string(item) for item in package.elements(by_kind["sharedStrings"], "si")]
    styles = _styles(package, by_kind["styles"]) if "styles" in by_kind else []
    book = next(package.elements(main, "workbook"), None)
    if book is None:
        raise UnreadableDocument("is damaged: it has no sheets")
    properties = book.find("workbookPr")
    from_1904 = properties is not None and properties.get("date1904") in {"1", "true"}
    budget, notes, sections = Budget(limits.max_chars), [], []
    cells_left = limits.max_cells
    for number, sheet in enumerate(book.iterfind("sheets/sheet"), 1):
        kind, target = links.get(sheet.get("rel:id", ""), ("", ""))
        title = sheet.get("name", "") + (" (hidden)" if sheet.get("state", "visible") != "visible" else "")
        if kind != "worksheet" or not package.has(target):
            sections.append(Section(number, title, "[a chart or another sheet without cells]"))
            continue
        rows: list[tuple[int, dict[int, str]]] = []
        formulas: list[str] = []
        for position, row in enumerate(package.elements(target, "row"), 1):
            values: dict[int, str] = {}
            for place, cell in enumerate(row.iterfind("c")):
                column = _column(cell.get("r", ""), place)
                formula = cell.findtext("f")
                text = _value(cell, shared, styles, from_1904)
                if formula:
                    if len(formulas) < MAX_LISTED_FORMULAS:
                        formulas.append(f"{cell.get('r', '')} ={formula}")
                    text = text or f"={formula}"
                if text:
                    values[column] = " ".join(text.split())
            cells_left -= len(values)
            if cells_left < 0 or not budget.spend("".join(values.values())):
                break
            if values:
                index = row.get("r", "")
                rows.append((int(index) if index.isdigit() else position, values))
        lines, header = _grid(rows, budget)
        if formulas:
            lines += ["", "Formulas: " + "; ".join(formulas)]
        sections.append(Section(number, title, "\n".join(lines) or "[empty sheet]", header))
        if cells_left < 0 or budget.left < 0:
            notes.append(f"The workbook is larger than the limit. Sheet {number} ends early and later sheets are missing.")
            break
    return Contents("Excel workbook", "Sheet", sections, notes)


def _string(item: Element) -> str:
    # Phonetic guides repeat the text in another script.
    return "".join(
        node.text or ""
        for part in item
        if part.tag != "rPh"
        for node in ([part] if part.tag == "t" else part.iterfind("t"))
    )


def _styles(package: Package, name: str) -> list[_Style]:
    sheet = next(package.elements(name, "styleSheet"), None) if package.has(name) else None
    if sheet is None:
        return []
    custom = {item.get("numFmtId"): item.get("formatCode", "") for item in sheet.iterfind("numFmts/numFmt")}
    styles = []
    for item in sheet.iterfind("cellXfs/xf"):
        number = item.get("numFmtId", "0")
        # Colors, currencies, and quoted words may contain the letters dates use.
        code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.|_.', "", custom.get(number, ""))
        known = int(number) if number.isdigit() else 0
        styles.append(
            _Style(
                known in DATE_FORMATS or bool(re.search(r"[dmyhs]", code, re.IGNORECASE)),
                known in PERCENT_FORMATS or "%" in code,
            )
        )
    return styles


def _value(cell: Element, shared: list[str], styles: list[_Style], from_1904: bool) -> str:
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        inline = cell.find("is")
        return _string(inline) if inline is not None else ""
    raw = cell.findtext("v") or ""
    if kind == "s":
        return shared[int(raw)] if raw.isdigit() and int(raw) < len(shared) else ""
    if kind == "b":
        return "TRUE" if raw == "1" else "FALSE" if raw else ""
    if kind != "n" or not raw:
        return raw
    index = cell.get("s", "")
    style = styles[int(index)] if index.isdigit() and int(index) < len(styles) else _Style()
    try:
        number = float(raw)
        if style.date:
            return _date(number, from_1904)
        return f"{number * 100:.12g}%" if style.percent else f"{number:.15g}"
    except (ValueError, OverflowError):
        return raw


def _date(days: float, from_1904: bool) -> str:
    # Excel counts a 29 February 1900 that never was; 30 December 1899 allows for it.
    start = datetime(1904, 1, 1) if from_1904 else datetime(1899, 12, 30)
    moment = start + timedelta(seconds=round(days * 86_400))
    if 0 <= days < 1:
        return f"{moment:%H:%M:%S}"
    return f"{moment:%Y-%m-%d}" if moment.time() == datetime.min.time() else f"{moment:%Y-%m-%d %H:%M}"


def _column(reference: str, place: int) -> int:
    letters = re.match(r"[A-Z]{1,3}", reference)
    if not letters:
        return place
    number = 0
    for letter in letters.group():
        number = number * 26 + ord(letter) - ord("A") + 1
    return number - 1


def _letters(column: int) -> str:
    name = ""
    column += 1
    while column:
        column, rest = divmod(column - 1, 26)
        name = chr(ord("A") + rest) + name
    return name


def _grid(rows: list[tuple[int, dict[int, str]]], budget: Budget) -> tuple[list[str], str]:
    """Write rows with their numbers and column letters, so a cell can be named."""
    if not rows:
        return [], ""
    columns = sorted({column for _, values in rows for column in values})
    filled = sum(len(values) for _, values in rows)
    if len(columns) * len(rows) > SPARSE_SHEET * (filled + len(columns)):
        return [
            f"Row {number}: " + "; ".join(f"{_letters(c)}{number} = {v}" for c, v in sorted(values.items()))
            for number, values in rows
        ], ""
    lines = [_row(["Row", *map(_letters, columns)])]
    for number, values in rows:
        line = _row([str(number), *(values.get(column, "") for column in columns)])
        if not budget.spend(line):
            break
        lines.append(line)
    return lines, "\n".join(lines[:2])


# MARK: PowerPoint


def read_slides(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    package = Package(stream, limits)
    main = package.main_part()
    links = package.links(main)
    show = next(package.elements(main, "presentation"), None)
    if show is None:
        raise UnreadableDocument("is damaged: it has no slides")
    budget, notes, sections = Budget(limits.max_chars), [], []
    for number, entry in enumerate(show.iterfind("sldIdLst/sldId"), 1):
        if number > limits.max_pages:
            notes.append(f"Only the first {limits.max_pages} slides were read.")
            break
        name = links.get(entry.get("rel:id", ""), ("", ""))[1]
        slide = next(package.elements(name, "sld"), None)
        if slide is None:
            continue
        title, lines = _slide(slide)
        for kind, target in package.links(name).values():
            if kind == "notesSlide" and package.has(target):
                for page in package.elements(target, "notes"):
                    spoken = _slide(page, only="body")[1]
                    if spoken:
                        lines += ["", "Speaker notes:", *spoken]
        text = _tidy("\n".join(lines))
        if not budget.spend(text):
            notes.append(f"The slides are longer than the limit. Slide {number} and later ones are missing.")
            break
        hidden = " (hidden)" if slide.get("show") == "0" else ""
        sections.append(Section(number, title + hidden, text or "[no text on this slide]"))
    return Contents("PowerPoint presentation", "Slide", sections, notes)


def _slide(slide: Element, only: str = "") -> tuple[str, list[str]]:
    title, lines = "", []
    for shape in slide.iter():
        if shape.tag == "sp":
            place = shape.find("nvSpPr/nvPr/ph")
            kind = place.get("type", "body") if place is not None else ""
            if only and kind != only or kind in {"sldNum", "dt", "ftr"}:
                continue
            body = shape.find("txBody")
            text = _paragraphs(body) if body is not None else []
            if kind in {"title", "ctrTitle"} and text and not title:
                title = " ".join(text)
                lines.insert(0, f"# {title}")
            else:
                lines.extend(text)
        elif shape.tag == "tbl" and not only:
            lines.append("")
            for row in shape.iterfind("tr"):
                lines.append(
                    _row(
                        " ".join(_paragraphs(body)) if (body := cell.find("txBody")) is not None else ""
                        for cell in row.iterfind("tc")
                    )
                )
            lines.append("")
    return title, lines


def _paragraphs(body: Element) -> list[str]:
    lines = []
    for paragraph in body.iterfind("p"):
        text = "".join(
            (item.findtext("t") or "") if item.tag in {"r", "fld"} else "\n" if item.tag == "br" else ""
            for item in paragraph
        ).strip()
        if text:
            lines.append(text)
    return lines


# MARK: Web pages, books, and rich text


class _DocumentText(_ReadableText):
    """Readable text that keeps table rows and headings."""

    def __init__(self) -> None:
        super().__init__("")
        self.title = ""
        self._in_title = False
        self._in_row = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        super().handle_starttag(tag, attrs)
        if self._skipping is not None:
            return
        if tag == "title":
            self._in_title = True
        elif tag in {"td", "th"}:
            self._write(" | " if self._in_row else "| ")
            self._in_row = True
        elif tag == "tr":
            self._end_row()
        elif self._in_row and tag in BLOCK_TAGS:
            self._write(" ")
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("#" * int(tag[1]) + " ")
        elif tag == "li":
            self.parts.append("- ")

    def handle_endtag(self, tag: str) -> None:
        skipping = self._skipping is not None
        super().handle_endtag(tag)
        if skipping:
            return
        if tag == "title":
            self._in_title = False
        elif tag in {"tr", "table"}:
            self._end_row()
        elif self._in_row and tag in BLOCK_TAGS:
            self._write(" ")

    def handle_data(self, data: str) -> None:
        if self._skipping is None and self._in_title:
            self.title += data
        else:
            super().handle_data(" ".join(data.splitlines()) if self._in_row else data)

    def _end_row(self) -> None:
        # The end tags of cells and rows may be left out.
        if self._in_row:
            self._write(" |\n")
        self._in_row = False

    def _write(self, text: str) -> None:
        """Put this in place of the line break that the tag has just caused."""
        if self.parts and self.parts[-1] == "\n":
            self.parts.pop()
        self.parts.append(text)


def html_section(html: str) -> tuple[str, str]:
    reader = _DocumentText()
    reader.feed(html)
    reader.close()
    lines = (" ".join(line.split()) for line in "".join(reader.parts).splitlines())
    # A bullet or heading mark whose text is on the next line belongs to it.
    text = re.sub(r"^(-|#{1,6})\n(?!\||#|- )", r"\1 ", "\n".join(line for line in lines if line), flags=re.M)
    return " ".join(reader.title.split()), text


def read_html(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    title, text = html_section(decode(stream.read()))
    return _one_section("Web page", title, text, limits)


def read_rich_text(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    return _one_section("RTF document", "", _part("document_rtf").rtf_text(stream.read()), limits)


def _one_section(kind: str, title: str, text: str, limits: WorkerLimits) -> Contents:
    notes = []
    if len(text) > limits.max_chars:
        text = text[: limits.max_chars]
        notes.append("The document is longer than the limit, so its end is missing.")
    return Contents(kind, "Section", [Section(1, title, text)] if text else [], notes)


def read_book(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    package = Package(stream, limits)
    if package.has("META-INF/encryption.xml") and package.has("META-INF/rights.xml"):
        raise UnreadableDocument("is copy-protected")
    root = next(package.elements("META-INF/container.xml", "rootfile"), None)
    main = _inside("", root.get("full-path", "")) if root is not None else ""
    book = next(package.elements(main, "package"), None)
    if book is None:
        raise UnreadableDocument("is damaged: it has no contents")
    files = {item.get("id"): item.get("href", "") for item in book.iterfind("manifest/item")}
    budget, notes, parts = Budget(limits.max_chars), [], []
    for item in book.iterfind("spine/itemref"):
        name = _inside(posixpath.dirname(main), unquote(files.get(item.get("idref"), "")))
        if not package.has(name):
            continue
        title, text = html_section(decode(package.read(name)))
        if not budget.spend(text):
            notes.append("The book is longer than the limit, so its end is missing.")
            break
        parts.append((title, [text]))
    return Contents("EPUB book", "Chapter", _sections(parts), notes)


def read_table(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    text = _plain(stream.read())
    try:
        dialect: Any = csv.Sniffer().sniff(text[:CSV_SAMPLE_CHARS], delimiters=CSV_DELIMITERS)
    except csv.Error:
        dialect = csv.excel_tab if text.partition("\n")[0].count("\t") else csv.excel
    csv.field_size_limit(MAX_CSV_FIELD)
    budget, notes, lines = Budget(limits.max_chars), [], []
    cells = 0
    for number, values in enumerate(csv.reader(io.StringIO(text, newline=""), dialect), 1):
        cells += len(values)
        line = _row([str(number), *values])
        if cells > limits.max_cells or not budget.spend(line):
            notes.append(f"The table is larger than the limit, so rows from {number} on are missing.")
            break
        if any(value.strip() for value in values):
            lines.append(line)
    sections = [Section(1, "", "\n".join(lines), lines[0])] if lines else []
    return Contents("table", "Table", sections, notes)


def _plain(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # What Excel writes when it is not asked for UTF-8.
        return data.decode("cp1252", errors="replace")


# MARK: PDF


def read_pdf(stream: BinaryIO, limits: WorkerLimits) -> Contents:
    document = _pdf(stream)
    budget, notes, sections = Budget(limits.max_chars), [], []
    if document.page_count > limits.max_pages:
        notes.append(f"Only the first {limits.max_pages} of {document.page_count} pages were read.")
    for index in range(min(document.page_count, limits.max_pages)):
        text = document.page_text(index)
        if not budget.spend(text or ""):
            notes.append(f"The document is longer than the limit, so pages from {index + 1} on are missing.")
            break
        sections.append(Section(index + 1, text=text or "", scanned=text is None))
    return Contents("PDF", "Page", sections, notes)


def recognize_pages(stream: BinaryIO, limits: WorkerLimits, pages: list[int]) -> Contents:
    """Read the text in the pictures of scanned pages."""
    if sys.platform != "darwin":
        raise UnreadableDocument("contains scanned pages, which can only be read on a Mac")
    document, recognizer = _pdf(stream), _part("document_vision").TextRecognizer()
    sections = []
    for number in pages[: limits.max_scanned_pages]:
        if not 1 <= number <= document.page_count:
            continue
        try:
            image = document.page_image(number - 1)
        except ValueError as exc:
            sections.append(Section(number, text=f"[this page could not be read: {exc}]"))
            continue
        sections.append(Section(number, text=recognizer.read(image) or "[no text on this page]"))
    return Contents("PDF", "Page", sections)


def _pdf(stream: BinaryIO) -> Any:
    reader = _part("document_pdf")
    try:
        return reader.PDFFile(stream.read())
    except reader.LockedDocument:
        raise UnreadableDocument("needs a password") from None


def _part(name: str) -> Any:
    """Load what only some documents need."""
    return importlib.import_module(f".{name}" if __package__ else name, __package__)


READERS: dict[str, Callable[[BinaryIO, WorkerLimits], Contents]] = {
    ".pdf": read_pdf,
    ".docx": read_word,
    ".docm": read_word,
    ".rtf": read_rich_text,
    ".xlsx": read_workbook,
    ".xlsm": read_workbook,
    ".pptx": read_slides,
    ".pptm": read_slides,
    ".epub": read_book,
    ".html": read_html,
    ".htm": read_html,
    ".csv": read_table,
    ".tsv": read_table,
}


FAILURES = (
    expat.ExpatError, zipfile.BadZipFile, zlib.error, csv.Error, EOFError, KeyError, NotImplementedError,
    OSError, RecursionError, ValueError,
)


def _limit_process(seconds: int, memory_bytes: int) -> None:
    """A second line of defense; the parent also watches time and memory."""
    limits = {resource.RLIMIT_CPU: seconds, resource.RLIMIT_FSIZE: 0, resource.RLIMIT_CORE: 0}
    if sys.platform != "darwin":
        # macOS accepts this one but does not enforce it.
        limits[resource.RLIMIT_AS] = memory_bytes
    for name, value in limits.items():
        resource.setrlimit(name, (value, value))


def main() -> int:
    guarded = _part("quiet_exit").exit_quietly_on_crash()
    if sys.platform == "darwin" and not guarded:
        return 1
    request = json.loads(sys.argv[1])
    sys.path.extend(request["packages"])
    if request.get("prepare"):
        image = _pdf(io.BytesIO(SAMPLE_PAGE)).page_image(0)
        _part("document_vision").TextRecognizer().prepare(image)
        sys.stdout.write("{}")
        return 0
    _limit_process(request["seconds"], request["memory_bytes"])
    limits = WorkerLimits(**request["limits"])
    try:
        if request["scan"]:
            contents = recognize_pages(sys.stdin.buffer, limits, request["scan"])
        else:
            contents = READERS[request["suffix"]](sys.stdin.buffer, limits)
        for section in contents.sections:
            section.title = " ".join(UNREADABLE.sub("", section.title).split())
            section.text = UNREADABLE.sub("", section.text).strip()
        result = asdict(contents)
    except UnreadableDocument as exc:
        result = {"error": str(exc)}
    except FAILURES as exc:
        if type(exc).__name__ == "RecognitionUnavailable":
            result = {"unprepared": True}
        else:
            # The details describe the parser, which helps nobody who only has the file.
            result = {"error": "is damaged, or is not the kind of file its name says"}
    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
