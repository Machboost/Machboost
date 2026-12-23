"""Read and change files of a project without ever following a link out of it.

A path is checked first and used later. In between, a command still running in the
background could swap a folder for a link to somewhere else, and these tools are not
confined like it is. So every folder on the way is opened one by one, and none may be a link.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
from typing import Iterator

FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
# Opening a pipe or a device must not wait for the other side.
FILE = os.O_NOFOLLOW | os.O_NONBLOCK


def read_inside(root: Path, path: Path) -> bytes:
    with _parent(root, path) as (folder, name):
        with os.fdopen(os.open(name, os.O_RDONLY | FILE, dir_fd=folder), "rb") as stream:
            _require_file(stream.fileno(), path)
            return stream.read()


def write_inside(root: Path, path: Path, content: bytes) -> None:
    """Write in place, which keeps the permissions of the file."""
    with _parent(root, path, create=True) as (folder, name):
        descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | FILE, 0o666, dir_fd=folder)
        with os.fdopen(descriptor, "wb") as stream:
            _require_file(stream.fileno(), path)
            os.ftruncate(stream.fileno(), 0)
            stream.write(content)


def remove_inside(root: Path, path: Path) -> None:
    with _parent(root, path) as (folder, name):
        try:
            os.unlink(name, dir_fd=folder)
        except FileNotFoundError:
            pass


def _require_file(descriptor: int, path: Path) -> None:
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        raise OSError(f"not a regular file: {path.name}")


@contextmanager
def _parent(root: Path, path: Path, *, create: bool = False) -> Iterator[tuple[int, str]]:
    *folders, name = path.relative_to(root).parts
    descriptor = os.open(root, FOLDER)
    try:
        for part in folders:
            if create:
                try:
                    os.mkdir(part, dir_fd=descriptor)
                except FileExistsError:
                    pass
            following = os.open(part, FOLDER, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = following
        yield descriptor, name
    finally:
        os.close(descriptor)
