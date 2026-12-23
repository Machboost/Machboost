import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from machboost.mlx_build import (
    COMPATIBLE_BUILD_ENV,
    MODERN_BUILD_FOLDER,
    modern_build,
    select_mlx_build,
)


class MLXBuildTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runtime = Path(folder.name)
        self.folder = self.runtime / MODERN_BUILD_FOLDER
        (self.folder / "mlx" / "lib").mkdir(parents=True)
        (self.folder / "mlx" / "lib" / "mlx.metallib").touch()

    def test_only_systems_that_can_run_it_use_the_newer_build(self):
        for macos, expected in {
            "14.5": None, "15.7.1": None, "26.1": None, "": None,
            "26.2": self.folder, "26.10.1": self.folder, "27.3": self.folder,
        }.items():
            self.assertEqual(modern_build(self.runtime, macos), expected, macos)

    def test_a_missing_or_incomplete_build_is_ignored(self):
        (self.folder / "mlx" / "lib" / "mlx.metallib").unlink()
        self.assertIsNone(modern_build(self.runtime, "27.0"))

    def select(self, macos="27.0", modules=None, **environment):
        with (
            patch.object(sys, "prefix", str(self.runtime / "python")),
            patch.object(sys, "path", ["existing"]),
            patch.dict(sys.modules, modules or {}),
            patch.dict(os.environ, environment),
            patch("platform.mac_ver", return_value=(macos, ("", "", ""), "arm64")),
        ):
            if not modules:
                sys.modules.pop("mlx.core", None)
            select_mlx_build()
            select_mlx_build()
            return sys.path

    def test_the_newer_build_comes_first_on_the_import_path_once(self):
        self.assertEqual(self.select(), [str(self.folder), "existing"])
        self.assertEqual(self.select("14.0"), ["existing"])

    def test_the_older_build_can_be_forced_and_a_loaded_one_is_kept(self):
        self.assertEqual(self.select(**{COMPATIBLE_BUILD_ENV: "1"}), ["existing"])
        self.assertEqual(self.select(modules={"mlx.core": object()}), ["existing"])


if __name__ == "__main__":
    unittest.main()
