"""HTTP surface for reading a document that the app attached to a chat."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .documents import DocumentDesk, DocumentError


DOCUMENT_PATH = "/api/documents/read"
DEFAULT_EXCERPT_CHARS = 48_000
MAX_EXCERPT_CHARS = 400_000


class DocumentEndpoints:
    """Read files the owner named. Only for callers that may read any file on this Mac."""

    def __init__(self, desk: Optional[DocumentDesk] = None) -> None:
        self.desk = desk or DocumentDesk()

    def read(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Return the document, or the parts that fit the question if it is too long."""
        path = payload.get("path")
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError("path must be the full path of a file")
        limit = payload.get("max_chars", DEFAULT_EXCERPT_CHARS)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 < limit <= MAX_EXCERPT_CHARS:
            raise ValueError(f"max_chars must be from 1 to {MAX_EXCERPT_CHARS}")
        file = Path(path)
        if not self.desk.opens(file):
            raise ValueError("path must be an existing document")
        name = str(payload.get("name") or file.name)
        try:
            excerpt = self.desk.excerpt(
                file, str(payload.get("question") or ""), name=name, max_chars=limit
            )
            document = self.desk.reader.read(file)
            if not document.characters and not document.unrecognized:
                raise DocumentError(f"{file.name} has no text.")
        except DocumentError as exc:
            # Attachments are stored under another name than the one people know.
            message = str(exc).replace(file.name, name)
            return 422, {"error": message, "code": "document_unreadable"}
        return 200, {
            "schema": "machboost.document.v1",
            "name": name,
            "kind": document.kind,
            "unit": document.unit,
            "sections": len(document.sections),
            "characters": document.characters,
            "scanned": len(document.unrecognized),
            "notes": list(document.notes),
            "text": excerpt.text,
            "complete": excerpt.complete,
        }
