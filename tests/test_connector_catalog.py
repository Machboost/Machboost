from __future__ import annotations

import json
from pathlib import Path
import unittest

from machboost.connector_catalog import CATALOG_FILE, CatalogConnector, FileConnectorCatalog

RESPONSE_FIELDS = {
    "id", "name", "description", "homepage", "transport", "url", "command", "args", "fields",
}


class ConnectorCatalogTests(unittest.TestCase):
    def test_entries_match_the_api_contract(self) -> None:
        connectors = [item.to_dict() for item in FileConnectorCatalog().connectors()]

        self.assertGreater(len(connectors), 0)
        self.assertEqual(len({item["id"] for item in connectors}), len(connectors))
        for item in connectors:
            with self.subTest(connector=item["id"]):
                self.assertEqual(set(item), RESPONSE_FIELDS)
                self.assertTrue(item["homepage"].startswith("https://"))
                for field in item["fields"]:
                    self.assertEqual(
                        set(field), {"name", "label", "kind", "secret", "required"}
                    )
                    self.assertEqual(field["kind"], "header" if item["url"] else "env")

    def test_every_entry_cites_its_source_and_holds_no_value(self) -> None:
        for row in json.loads(CATALOG_FILE.read_text(encoding="utf-8"))["connectors"]:
            with self.subTest(connector=row["id"]):
                self.assertTrue(row["source"].startswith("https://"))
                self.assertFalse(any("value" in field for field in row["fields"]))

    def test_mismatched_transport_is_rejected(self) -> None:
        values = dict(id="x", name="x", description="", homepage="", args=(), fields=())
        for transport, url, command in (
            ("http", None, None),
            ("http", "http://plain.example", None),
            ("stdio", None, None),
            ("other", None, "npx"),
        ):
            with self.subTest(transport=transport), self.assertRaises(ValueError):
                CatalogConnector(transport=transport, url=url, command=command, **values)

    def test_catalog_file_is_packaged(self) -> None:
        project = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        packaged = project.split("[tool.setuptools.package-data]")[1]
        for name in (CATALOG_FILE.name, "page_kit.css", "page_kit.js"):
            self.assertIn(f'"{name}"', packaged)


if __name__ == "__main__":
    unittest.main()
