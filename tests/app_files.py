"""Keep tests away from the files of the app installed on the same Mac."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def use_temporary_app_files() -> None:
    """Call from ``setUpModule``. Servers without explicit stores use the real ones otherwise."""
    folder = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(folder.cleanup)
    home = Path(folder.name)
    paths = patch.dict(
        "os.environ",
        {"MACHBOOST_HOME": str(home), "MACHBOOST_WORKSPACE_HOME": str(home / "workspaces")},
    )
    paths.start()
    unittest.addModuleCleanup(paths.stop)
