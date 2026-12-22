"""Create local state that other accounts on this machine cannot read."""

from __future__ import annotations

import os
from pathlib import Path


PRIVATE_DIRECTORY = 0o700
PRIVATE_FILE = 0o600


def private_directory(path: Path) -> Path:
    """Create a directory for this user only. Existing directories are unchanged."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir(mode=PRIVATE_DIRECTORY, exist_ok=True)
    return path


def private_file(path: Path) -> Path:
    """Restrict a file before it is first written.

    SQLite gives its write-ahead log the same mode as the database, so the
    database must be private before the first connection opens it.
    """
    private_directory(path.parent)
    try:
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, PRIVATE_FILE))
        for item in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if item.exists():
                os.chmod(item, PRIVATE_FILE)
    except OSError:
        # Shared or read-only locations keep the permissions their owner chose.
        pass
    return path
