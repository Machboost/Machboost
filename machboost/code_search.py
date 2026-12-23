"""Regular-expression search for Macs without ripgrep.

Runs as its own process: Python cannot interrupt a pattern that backtracks
without end, but the caller can stop a process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterator, Sequence


def candidate_files(base: Path, skip: Sequence[str]) -> Iterator[Path]:
    if base.is_file():
        yield base
        return
    for current, directories, names in os.walk(base):
        directories[:] = sorted(name for name in directories if name not in skip)
        for name in sorted(names):
            yield Path(current) / name


def search(request: dict[str, Any]) -> list[tuple[str, int, str]]:
    query = request["query"]
    # Like ripgrep's smart case: capitals in the query make it exact.
    pattern = re.compile(query, 0 if any(map(str.isupper, query)) else re.IGNORECASE)
    root = Path(request["root"])
    rows: list[tuple[str, int, str]] = []
    for path in candidate_files(Path(request["base"]), request["skip"]):
        try:
            # A symlinked file may point outside the workspace.
            if not path.resolve().is_relative_to(root) or not path.is_file():
                continue
            if path.stat().st_size > request["max_bytes"]:
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        rows.extend(
            (path.relative_to(root).as_posix(), index, line)
            for index, line in enumerate(lines, 1)
            if pattern.search(line)
        )
        if len(rows) >= request["max_matches"]:
            break
    return rows


def main() -> int:
    try:
        rows = search(json.load(sys.stdin))
    except re.error as exc:
        print(f"invalid regular expression: {exc}", file=sys.stderr)
        return 2
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
