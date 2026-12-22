"""Well-known connectors a person can choose to add.

The entries are data: reading them contacts nothing, starts nothing, and enables
nothing. Each was checked against its vendor's own documentation, linked in the
file's ``source`` field, on the file's ``checked`` date.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional, Protocol

CATALOG_PATH = "/api/connectors/catalog"
CATALOG_FILE = Path(__file__).with_name("connector_catalog.json")


@dataclass(frozen=True)
class ConnectorField:
    name: str
    label: str
    kind: str
    secret: bool
    required: bool

    def __post_init__(self) -> None:
        if self.kind not in {"header", "env"}:
            raise ValueError(f"{self.name}: kind must be header or env")


@dataclass(frozen=True)
class CatalogConnector:
    id: str
    name: str
    description: str
    homepage: str
    transport: str
    url: Optional[str]
    command: Optional[str]
    args: tuple[str, ...]
    fields: tuple[ConnectorField, ...]

    def __post_init__(self) -> None:
        if self.transport == "http":
            valid = bool(self.url) and self.url.startswith("https://") and self.command is None
        else:
            valid = self.transport == "stdio" and bool(self.command) and self.url is None
        if not valid:
            raise ValueError(f"{self.id}: transport does not match its url or command")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "args": list(self.args), "fields": [asdict(f) for f in self.fields]}


class ConnectorCatalog(Protocol):
    def connectors(self) -> list[CatalogConnector]: ...


class FileConnectorCatalog:
    def __init__(self, path: Path = CATALOG_FILE) -> None:
        self.path = path

    def connectors(self) -> list[CatalogConnector]:
        rows = json.loads(self.path.read_text(encoding="utf-8"))["connectors"]
        return [
            CatalogConnector(
                **{
                    **{key: value for key, value in row.items() if key != "source"},
                    "args": tuple(row["args"]),
                    "fields": tuple(ConnectorField(**field) for field in row["fields"]),
                }
            )
            for row in rows
        ]
