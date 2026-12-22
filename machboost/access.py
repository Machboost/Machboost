"""What an authenticated principal may do once a request reaches the runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Protocol

from .team import TeamAccessError, TeamPrincipal
from .workspace import Workspace, WorkspaceStore


ACCESS_OPTION = "_access"
SCHEDULER_TENANT_FIELDS = {"queued_by_tenant"}


class RequestAccess(Protocol):
    @property
    def trusts_host_paths(self) -> bool:
        """Whether request fields may name files on the server or private URLs."""

    @property
    def may_fetch_models(self) -> bool:
        """Whether a request may load a model that is not already downloaded."""


@dataclass(frozen=True)
class PrincipalAccess:
    trusts_host_paths: bool = True
    may_fetch_models: bool = True

    @classmethod
    def for_principal(cls, principal: TeamPrincipal) -> "PrincipalAccess":
        return cls(
            trusts_host_paths=principal.kind == "admin",
            may_fetch_models=principal.permits("models:write"),
        )


def request_access(options: dict[str, Any]) -> RequestAccess:
    """Read the server-set access record. Direct library calls are trusted."""
    access = options.get(ACCESS_OPTION)
    return access if isinstance(access, PrincipalAccess) else PrincipalAccess()


def require_inference(principal: TeamPrincipal, *models: Optional[str]) -> None:
    require_permission(principal, "inference")
    require_models(principal, *models)


def require_models(principal: TeamPrincipal, *models: Optional[str]) -> None:
    for model in models:
        if model and not principal.permits_model(model):
            raise TeamAccessError("model is not allowed for this key", reason="model_denied")


def require_permission(principal: TeamPrincipal, scope: str) -> None:
    if not principal.permits(scope):
        raise TeamAccessError(f"key lacks {scope} scope", reason="scope_denied")


class PrincipalWorkspaces:
    """A workspace store limited to what one team key may read."""

    def __init__(self, store: WorkspaceStore, principal: TeamPrincipal) -> None:
        self._store = store
        self._principal = principal

    def list(self) -> list[Workspace]:
        return [
            item for item in self._store.list() if self._principal.permits_workspace(item.id)
        ]

    def get(self, workspace_id: str) -> Workspace:
        self._require(workspace_id)
        return self._store.get(workspace_id)

    def query(self, workspace_id: str, *args: Any, **kwargs: Any) -> Any:
        self._require(workspace_id)
        return self._store.query(workspace_id, *args, **kwargs)

    def file_digests(self, workspace_id: str, *args: Any, **kwargs: Any) -> dict[str, str]:
        self._require(workspace_id)
        return self._store.file_digests(workspace_id, *args, **kwargs)

    def index(self, workspace_id: str, **kwargs: Any) -> Any:
        self._require(workspace_id, scope="workspaces:write")
        return self._store.index(workspace_id, **kwargs)

    def remove(self, workspace_id: str) -> bool:
        self._require(workspace_id, scope="workspaces:write")
        return self._store.remove(workspace_id)

    def register(self, path: str, **kwargs: Any) -> Workspace:
        if self._principal.allowed_workspaces:
            raise TeamAccessError(
                "this key is limited to specific workspaces", reason="workspace_denied"
            )
        require_permission(self._principal, "workspaces:write")
        return self._store.register(path, **kwargs)

    def _require(self, workspace_id: str, *, scope: str = "workspaces:read") -> None:
        require_permission(self._principal, scope)
        if not self._principal.permits_workspace(workspace_id):
            raise TeamAccessError(
                "workspace is not allowed for this key", reason="workspace_denied"
            )


def visible_models(rows: Iterable[dict[str, Any]], principal: TeamPrincipal) -> list[dict[str, Any]]:
    """Hide other people's identities from resident model details."""
    if principal.kind == "admin":
        return list(rows)
    return [
        {
            **row,
            "scheduler": {
                key: value
                for key, value in row["scheduler"].items()
                if key not in SCHEDULER_TENANT_FIELDS
            },
        }
        for row in rows
    ]


def visible_metrics(metrics: dict[str, Any], principal: TeamPrincipal) -> dict[str, Any]:
    if principal.kind == "admin":
        return metrics
    operations = metrics["operations"]
    active = [row for row in operations["active"] if row["principal_id"] == principal.id]
    return {
        **{key: value for key, value in metrics.items() if key != "team"},
        "models": visible_models(metrics["models"], principal),
        "operations": {
            **operations,
            "active": active,
            "by_model": {
                name: row
                for name, row in operations.get("by_model", {}).items()
                if principal.permits_model(name)
            },
        },
    }
