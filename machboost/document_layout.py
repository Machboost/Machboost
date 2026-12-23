"""Put the pieces of a page back into reading order, and its tables into rows.

A PDF says where each letter goes, not which column or table cell it belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Iterable, Sequence


# A gap this many letters wide separates table cells. Spaces between words are narrower.
CELL_GAP = 2.2
# Pieces this long are sentences rather than table cells.
PROSE_CHARS = 20
# This many sentences that start at the same place make a column of text.
MIN_COLUMN_LINES = 5
# How far apart, in letters, the lines of one column may start.
COLUMN_SLACK = 2.0


@dataclass(frozen=True)
class Piece:
    """Text without a wide gap in it. Positions grow to the right and upwards."""

    text: str
    left: float
    right: float
    bottom: float
    top: float

    @property
    def middle(self) -> float:
        return (self.bottom + self.top) / 2

    @property
    def height(self) -> float:
        return self.top - self.bottom

    @property
    def letter(self) -> float:
        return (self.right - self.left) / max(1, len(self.text))


def page_text(pieces: Sequence[Piece]) -> str:
    pieces = [piece for piece in pieces if piece.text.strip()]
    if not pieces:
        return ""
    return "\n".join(_lines(_columns(pieces)))


def _columns(pieces: list[Piece]) -> Iterable[list[Piece]]:
    """Yield groups of pieces to read one after the other."""
    starts = _column_starts(pieces)
    if len(starts) < 2:
        yield pieces
        return
    slack = COLUMN_SLACK * median(piece.letter for piece in pieces)
    edges = [start - slack for start in starts[1:]]
    # What reaches across a gap between columns, such as a title, ends the columns above it.
    band: list[Piece] = []
    for piece in sorted(pieces, key=lambda item: -item.middle):
        if any(piece.left < edge and piece.right > edge + slack for edge in edges):
            yield from _split(band, edges)
            band = []
            yield [piece]
        else:
            band.append(piece)
    yield from _split(band, edges)


def _split(band: list[Piece], edges: Sequence[float]) -> Iterable[list[Piece]]:
    columns: list[list[Piece]] = [[] for _ in range(len(edges) + 1)]
    for piece in band:
        columns[sum(piece.left >= edge for edge in edges)].append(piece)
    prose = [sum(len(piece.text) >= PROSE_CHARS for piece in column) for column in columns]
    if sum(count >= 2 for count in prose) >= 2:
        yield from (column for column in columns if column)
    elif band:
        # Beside each other but not sentences: a table, or a figure's labels.
        yield band


def _column_starts(pieces: Sequence[Piece]) -> list[float]:
    """Find where columns of sentences start, from left to right."""
    groups: list[list[Piece]] = []
    for piece in sorted((item for item in pieces if len(item.text) >= PROSE_CHARS), key=lambda item: item.left):
        if groups and piece.left - groups[-1][0].left <= COLUMN_SLACK * piece.letter:
            groups[-1].append(piece)
        else:
            groups.append([piece])
    columns: list[list[Piece]] = []
    for group in groups:
        if len(group) < MIN_COLUMN_LINES:
            continue
        # An indented list starts further right but lies inside the column before it.
        if columns and median(item.right for item in columns[-1]) > group[0].left:
            continue
        columns.append(group)
    return [column[0].left for column in columns]


def _lines(groups: Iterable[list[Piece]]) -> Iterable[str]:
    for group in groups:
        table: list[list[Piece]] = []
        for row in [*_rows(group), []]:
            if len(row) > 1:
                table.append(row)
                continue
            yield from _table(table)
            table = []
            if row:
                yield row[0].text


def _rows(pieces: Iterable[Piece]) -> list[list[Piece]]:
    rows: list[list[Piece]] = []
    for piece in sorted(pieces, key=lambda item: -item.middle):
        last = rows[-1][-1] if rows else None
        if last and last.middle - piece.middle < 0.5 * min(last.height, piece.height):
            rows[-1].append(piece)
        else:
            rows.append([piece])
    return [_joined(sorted(row, key=lambda item: item.left)) for row in rows]


def _joined(row: list[Piece]) -> list[Piece]:
    """Join what only looked apart, such as a word in another font."""
    result: list[Piece] = []
    for piece in row:
        last = result[-1] if result else None
        if last and piece.left - last.right <= CELL_GAP * min(last.letter, piece.letter):
            result[-1] = Piece(
                f"{last.text} {piece.text}", last.left, max(last.right, piece.right),
                min(last.bottom, piece.bottom), max(last.top, piece.top),
            )
        else:
            result.append(piece)
    return result


def _table(rows: Sequence[Sequence[Piece]]) -> list[str]:
    """Line cells up by position, so an empty cell does not shift the ones after it."""
    if len(rows) < 2:
        # One wide gap is more often a heading number or a sentence end than a table.
        return ["  ".join(cell.text for cell in row) for row in rows]
    columns: list[list[float]] = []
    for cell in sorted((cell for row in rows for cell in row), key=lambda item: item.left):
        if columns and cell.left <= columns[-1][1]:
            columns[-1][1] = max(columns[-1][1], cell.right)
        else:
            columns.append([cell.left, cell.right])
    lines = []
    for row in rows:
        places = [next(i for i, (_, end) in enumerate(columns) if cell.left <= end) for cell in row]
        if len(set(places)) < len(places):
            # The lines share no columns, so only the gaps are certain.
            return ["| " + " | ".join(cell.text for cell in line) + " |" for line in rows]
        texts = dict(zip(places, (cell.text for cell in row)))
        lines.append("| " + " | ".join(texts.get(i, "") for i in range(len(columns))) + " |")
    return lines
