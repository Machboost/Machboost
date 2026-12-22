from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from machboost.access import PrincipalAccess
from machboost.model_trust import (
    TRUSTED_REPOS_ENV,
    DownloadedModelsOnly,
    is_trusted,
    refuse_repository_code,
    repository_code,
    trust_repositories,
    without_repository_code,
)
from machboost.team import TeamAccessError


class ModelTrustTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        environment = patch.dict("os.environ", {TRUSTED_REPOS_ENV: ""})
        environment.start()
        self.addCleanup(environment.stop)

    def write_config(self, **config) -> str:
        (self.repo / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return str(self.repo)

    def test_repository_code_is_overridden_unless_trusted(self) -> None:
        self.assertEqual(
            without_repository_code("owner/repo", {"a": 1}), {"a": 1, "model_file": None}
        )
        trust_repositories(["Owner/Repo"])
        self.assertIsNone(without_repository_code("owner/repo", None))
        self.assertTrue(is_trusted("OWNER/repo"))
        self.assertFalse(is_trusted("owner/other"))

    def test_loaders_without_an_override_refuse_repository_code(self) -> None:
        path = self.write_config(model_type="custom", model_file="arch.py")
        self.assertEqual(repository_code(path), "arch.py")
        with self.assertRaisesRegex(ValueError, "--trust-repo"):
            refuse_repository_code(path)
        trust_repositories([path])
        refuse_repository_code(path)

    def test_ordinary_repositories_are_unaffected(self) -> None:
        refuse_repository_code(self.write_config(model_type="llama"))

    def test_limited_keys_load_only_downloaded_models(self) -> None:
        policy = DownloadedModelsOnly()
        limited = PrincipalAccess(trusts_host_paths=False, may_fetch_models=False)
        with patch("machboost.model_trust.cached_repo_path", return_value=self.repo):
            policy.check(["owner/cached"], limited)
            with self.assertRaises(TeamAccessError):
                policy.check([str(self.repo)], limited)
        with patch("machboost.model_trust.cached_repo_path", return_value=None):
            policy.check(["owner/missing"], PrincipalAccess())
            with self.assertRaises(TeamAccessError) as denied:
                policy.check(["owner/missing"], limited)
        self.assertEqual(denied.exception.reason, "model_not_downloaded")


if __name__ == "__main__":
    unittest.main()
