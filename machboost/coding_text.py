"""Find the text an edit refers to and turn patches into file changes.

Models rarely repeat a file byte for byte: they drop trailing spaces, shift the
indentation, or copy the line numbers they were shown. Each looser way of matching is
used only when it leads to exactly one place, so an edit is never a guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
from typing import Callable, Optional, Sequence

LINE_NUMBER = re.compile(r"^\s*\d+(?: {2}|\t|\|)")
RANGE_HEADER = re.compile(r"^-\d+(?:,\d+)? \+\d+(?:,\d+)? @@ ?")
MAX_HINT_CHARS = 200
MAX_SHOWN_LINES = 12


class EditError(ValueError):
    """The edit does not fit the file. The message says how to correct it."""


class AlreadyEdited(EditError):
    """The file seems to hold what an edit would have put there."""


@dataclass(frozen=True)
class Edit:
    old: str
    new: str
    replace_all: bool = False


@dataclass
class Hunk:
    anchor: str = ""
    old: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)


@dataclass
class FilePatch:
    path: str
    action: str
    hunks: list[Hunk] = field(default_factory=list)
    move_to: Optional[str] = None


def apply_edits(text: str, edits: Sequence[Edit]) -> tuple[str, int]:
    """Apply edits in order and return the new text with the number of places changed."""
    places = 0
    windows = "\r\n" in text
    if windows:
        # Models write bare newlines; the file gets its own line endings back.
        text = text.replace("\r\n", "\n")
    for index, edit in enumerate(edits, 1):
        try:
            text, count = _apply_edit(text, edit)
        except EditError as exc:
            where = f"edit {index} of {len(edits)}: " if len(edits) > 1 else ""
            raise type(exc)(f"{where}{exc}") from exc
        places += count
    return (text.replace("\n", "\r\n") if windows else text), places


def changed_lines(before: str, after: str) -> str:
    """The lines an edit left behind, so that nobody has to read the file again to see them."""
    old, new = before.splitlines(), after.splitlines()
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    end = 0
    while end < min(len(old), len(new)) - start and old[-1 - end] == new[-1 - end]:
        end += 1
    lines = new[start : len(new) - end]
    if not 0 < len(lines) <= MAX_SHOWN_LINES:
        return ""
    return "\n".join(f"{start + index + 1:>6}  {line[:MAX_HINT_CHARS]}" for index, line in enumerate(lines))


def _apply_edit(text: str, edit: Edit) -> tuple[str, int]:
    old, new = edit.old.replace("\r\n", "\n"), edit.new.replace("\r\n", "\n")
    if not old:
        raise EditError("old_text is empty")
    if old == new:
        raise EditError(
            "old_text and new_text are the same, so nothing would change. "
            "If the file already is as it should be, go on. Otherwise put the corrected code in new_text."
        )
    count = text.count(old)
    if count and edit.replace_all:
        return text.replace(old, new), count
    if count > 1:
        raise EditError(
            f"old_text must match exactly once; found {count} matches. "
            "Include more surrounding lines or set replace_all."
        )
    if count == 1:
        return text.replace(old, new, 1), 1
    found = _loose_block(text, old, new)
    if found is None and new.strip() and new in text:
        line = text.count("\n", 0, text.index(new)) + 1
        raise AlreadyEdited(
            f"old_text is not in the file, but new_text already is, at line {line}. "
            "If that is this change, it is done: go on with what is left."
        )
    if found is None:
        raise EditError(f"old_text must match exactly once; found 0 matches.{nearest(text, old)}")
    start, end, replacement = found
    return text[:start] + replacement + text[end:], 1


def _loose_block(text: str, old: str, new: str) -> Optional[tuple[int, int, str]]:
    lines = text.splitlines(keepends=True)
    variants = [(old, new)]
    if all(LINE_NUMBER.match(line) for line in old.splitlines()):
        variants.append(tuple(_without_numbers(part) for part in (old, new)))
        plain, replacement = variants[-1]
        if text.count(plain) == 1:
            start = text.index(plain)
            return start, start + len(plain), replacement
    for wanted_text, replacement in variants:
        wanted = wanted_text.splitlines()
        if not any(line.strip() for line in wanted):
            continue
        for simplify in (str.rstrip, str.strip):
            starts = _find(lines, wanted, simplify)
            if len(starts) > 1:
                break
            if starts:
                first = starts[0]
                block = lines[first : first + len(wanted)]
                if simplify is str.strip:
                    replacement = _reindent(replacement, wanted, block)
                begin = sum(map(len, lines[:first]))
                body = "".join(block)
                if not wanted_text.endswith("\n"):
                    body = body.rstrip("\n")
                return begin, begin + len(body), replacement
    return None


def as_written(text: str) -> str:
    """A whole file, without line numbers copied from how it was shown.

    Every line has to carry its own number exactly as read_file prints it, so a numbered list
    or a table that belongs in the file stays.
    """
    lines = text.splitlines(keepends=True)
    if not lines or any(
        not line.startswith(f"{number:>6}  ") and line.rstrip() != f"{number:>6}"
        for number, line in enumerate(lines, 1)
    ):
        return text
    return _without_numbers(text)


def _without_numbers(text: str) -> str:
    return "".join(LINE_NUMBER.sub("", line) for line in text.splitlines(keepends=True))


def _find(
    lines: Sequence[str], wanted: Sequence[str], simplify: Callable[[str], str], start: int = 0
) -> list[int]:
    target = [simplify(line) for line in wanted]
    simple = [simplify(line) for line in lines]
    return [
        index
        for index in range(start, len(simple) - len(target) + 1)
        if simple[index : index + len(target)] == target
    ]


def _reindent(text: str, wanted: Sequence[str], block: Sequence[str]) -> str:
    """Shift new text by the difference between the indentation given and the real one."""
    pairs = [(line, actual) for line, actual in zip(wanted, block) if line.strip()]
    given, actual = (row[: len(row) - len(row.lstrip())] for row in pairs[0])
    if actual.endswith(given):
        added = actual[: len(actual) - len(given)]
        return "".join(
            added + line if line.strip() else line for line in text.splitlines(keepends=True)
        )
    if given.endswith(actual):
        extra = given[: len(given) - len(actual)]
        return "".join(line.removeprefix(extra) for line in text.splitlines(keepends=True))
    return text


def nearest(text: str, old: str) -> str:
    """Show the closest line so that the next attempt can be exact."""
    first = next((line.strip() for line in old.splitlines() if line.strip()), "")
    lines = text.splitlines()
    close = difflib.get_close_matches(first, [line.strip() for line in lines], n=1)
    if not close:
        return " Read the file again before editing."
    number = next(index for index, line in enumerate(lines, 1) if line.strip() == close[0])
    return f" The closest line is {number}: {lines[number - 1][:MAX_HINT_CHARS]!r}"


def parse_patch(text: str) -> list[FilePatch]:
    """Read either the "*** Update File" format or a unified diff."""
    lines = text.replace("\r\n", "\n").splitlines()
    patches: list[FilePatch] = []
    current: Optional[FilePatch] = None
    source = ""
    for index, line in enumerate(lines):
        stripped = line.strip()
        following = lines[index + 1] if index + 1 < len(lines) else ""
        header = re.match(r"\*\*\* (Add|Update|Delete) File: *(.+)", stripped)
        if header:
            current = FilePatch(header[2].strip().strip("`\"'"), header[1].lower())
            patches.append(current)
        elif stripped.startswith("*** Move to:") and current is not None:
            current.move_to = stripped.partition(":")[2].strip()
        elif line.startswith("--- ") and following.startswith("+++ "):
            source = _diff_path(line)
        elif line.startswith("+++ ") and source:
            target = _diff_path(line)
            action = "add" if source == "/dev/null" else "delete" if target == "/dev/null" else "update"
            current = FilePatch(source if action == "delete" else target, action)
            if action == "update" and source != target:
                current.path, current.move_to = source, target
            patches.append(current)
            source = ""
        elif stripped.startswith("*** ") or line.startswith(
            ("diff --git ", "index ", "new file mode", "deleted file mode", "rename ", "similarity ")
        ) or stripped.startswith("```") or line.startswith("\\ No newline"):
            continue
        elif current is None:
            if stripped:
                raise EditError(
                    "a patch starts with '*** Update File: path', '*** Add File: path', or "
                    "'*** Delete File: path'"
                )
        elif line.startswith("@@"):
            anchor = RANGE_HEADER.sub("", line[2:].strip()).strip()
            current.hunks.append(Hunk(anchor.removesuffix("@@").strip()))
        elif current.action != "delete":
            if not current.hunks:
                current.hunks.append(Hunk())
            hunk = current.hunks[-1]
            if line.startswith("+"):
                hunk.new.append(line[1:])
            elif line.startswith("-"):
                hunk.old.append(line[1:])
            elif current.action == "add":
                # Many models forget the plus signs in a new file.
                hunk.new.append(line)
            else:
                context = line[1:] if line.startswith(" ") else line
                hunk.old.append(context)
                hunk.new.append(context)
    if not patches:
        raise EditError("the patch names no files")
    return patches


def _diff_path(line: str) -> str:
    path = line[4:].partition("\t")[0].strip()
    return path[2:] if path.startswith(("a/", "b/")) else path


def patched_text(text: str, patch: FilePatch) -> str:
    """Apply an update to a file, one part after another."""
    windows = "\r\n" in text
    lines = text.replace("\r\n", "\n").split("\n")
    position = 0
    if not any(hunk.old or hunk.new for hunk in patch.hunks) and not patch.move_to:
        raise EditError(f"the patch changes nothing in {patch.path}")
    for number, hunk in enumerate(patch.hunks, 1):
        if hunk.anchor:
            anchors = _find(lines, [hunk.anchor], str.strip, position)
            if anchors:
                # The named line may itself be repeated as the first line of the part.
                position = anchors[0]
        old, new = list(hunk.old), list(hunk.new)
        if not old:
            position = position + 1 if hunk.anchor else len(lines) - (lines[-1:] == [""])
            lines[position:position] = new
            position += len(new)
            continue
        while old and new and not old[-1].strip() and not new[-1].strip():
            if _place(lines, old, position) is not None:
                break
            # An empty line at the end usually only separates parts of the patch.
            old.pop()
            new.pop()
        start = _place(lines, old, position)
        if start is None:
            start = _place(lines, old, 0)
        if start is None:
            raise EditError(
                f"part {number} of the patch does not match {patch.path}."
                + nearest("\n".join(lines), "\n".join(old))
            )
        if [line.rstrip() for line in lines[start : start + len(old)]] != [
            line.rstrip() for line in old
        ]:
            new = _reindent("\n".join(new), old, lines[start : start + len(old)]).split("\n")
        lines[start : start + len(old)] = new
        position = start + len(new)
    result = "\n".join(lines)
    return result.replace("\n", "\r\n") if windows else result


def _place(lines: Sequence[str], old: Sequence[str], position: int) -> Optional[int]:
    if not old:
        return None
    for simplify in (str, str.rstrip, str.strip):
        found = _find(lines, old, simplify, position)
        if found:
            return found[0]
    return None
