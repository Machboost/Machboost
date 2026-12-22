"""Rules for loading models that a request names.

Some MLX repositories ship Python that mlx-lm imports while loading. Running it
means trusting the repository's owner with this account, so it is opt-in.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol

from .access import RequestAccess
from .models import cached_repo_path
from .team import TeamAccessError


TRUSTED_REPOS_ENV = "MACHBOOST_TRUSTED_REPOS"
# Config key naming the Python file that mlx-lm would import.
REPOSITORY_CODE_KEY = "model_file"


class ModelAvailability(Protocol):
    def check(self, models: Iterable[str], access: RequestAccess) -> None:
        """Raise if this request may not load these models."""


class AnyModelAvailable:
    def check(self, models: Iterable[str], access: RequestAccess) -> None:
        return None


class DownloadedModelsOnly:
    """Let limited keys load downloaded models, but not fetch or browse paths."""

    def check(self, models: Iterable[str], access: RequestAccess) -> None:
        if access.may_fetch_models:
            return
        for model in models:
            if Path(model).expanduser().exists() or cached_repo_path(model) is None:
                raise TeamAccessError(
                    f"{model} is not downloaded on this server; "
                    "downloading it requires the models:write scope",
                    reason="model_not_downloaded",
                )


def trusted_repositories() -> set[str]:
    return {
        entry.strip().lower()
        for entry in os.environ.get(TRUSTED_REPOS_ENV, "").split(",")
        if entry.strip()
    }


def trust_repositories(repositories: Iterable[str]) -> None:
    """Trust more repositories for the lifetime of this process."""
    os.environ[TRUSTED_REPOS_ENV] = ",".join(
        sorted(trusted_repositories() | {str(item).strip().lower() for item in repositories})
    )


def is_trusted(repository: str) -> bool:
    return repository.strip().lower() in trusted_repositories()


def without_repository_code(
    repository: str, model_config: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """Override the config so mlx-lm uses its built-in architecture instead."""
    if is_trusted(repository):
        return model_config
    return {**(model_config or {}), REPOSITORY_CODE_KEY: None}


def repository_code(repository: str) -> Optional[str]:
    """Return the Python file a repository asks to run, fetching only its config."""
    path = Path(repository).expanduser()
    try:
        if not path.exists():
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repository, "config.json")).parent
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (ImportError, OSError, ValueError):
        return None
    return str(config.get(REPOSITORY_CODE_KEY) or "") or None


def refuse_repository_code(repository: str) -> None:
    """For loaders that offer no way to override the repository's config."""
    if not is_trusted(repository) and repository_code(repository):
        raise ValueError(untrusted_code_message(repository))


def untrusted_code_message(repository: str) -> str:
    return (
        f"{repository} needs to run Python code from its repository. If you trust it, "
        f"restart with `machboost serve --trust-repo {repository}` "
        f"or add it to {TRUSTED_REPOS_ENV}."
    )
