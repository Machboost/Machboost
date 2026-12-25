from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .draft_catalog import draft_pair_for, draft_pair_named
from .image_models import (
    IMAGE_BACKEND,
    IMAGE_CAPABILITY,
    find_image_model,
    image_catalog_rows,
    image_model_path,
    image_runtime_available,
)


@dataclass(frozen=True)
class ModelAlias:
    name: str
    mlx: Optional[str]
    hf: Optional[str]
    capability: str = "chat"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ModelResolution:
    requested: str
    model: str
    backend: str
    alias: Optional[str] = None


@dataclass(frozen=True)
class DFlashAlias:
    name: str
    target: str
    draft: str
    download_size_gb: float
    minimum_memory_gb: float


@dataclass(frozen=True)
class OllamaMLXAlias:
    name: str
    model: str
    display_name: str
    source_repository: str
    capabilities: tuple[str, ...]
    download_size_gb: float
    minimum_memory_gb: float
    context_length: int


MODEL_ALIASES = {
    alias.name: alias
    for alias in (
        ModelAlias(
            "qwen2.5:0.5b",
            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "Qwen/Qwen2.5-0.5B-Instruct",
        ),
        ModelAlias(
            "qwen2.5:1.5b",
            "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ),
        ModelAlias(
            "qwen2.5:3b",
            "mlx-community/Qwen2.5-3B-Instruct-4bit",
            "Qwen/Qwen2.5-3B-Instruct",
        ),
        ModelAlias(
            "qwen2.5:7b",
            "mlx-community/Qwen2.5-7B-Instruct-4bit",
            "Qwen/Qwen2.5-7B-Instruct",
        ),
        ModelAlias(
            "qwen2.5-coder:3b",
            "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "code",
        ),
        ModelAlias(
            "qwen2.5-coder:7b",
            "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "code",
        ),
        ModelAlias(
            "llama3.2:1b",
            "mlx-community/Llama-3.2-1B-Instruct-4bit",
            "meta-llama/Llama-3.2-1B-Instruct",
        ),
        ModelAlias(
            "llama3.2:3b",
            "mlx-community/Llama-3.2-3B-Instruct-4bit",
            "meta-llama/Llama-3.2-3B-Instruct",
        ),
        ModelAlias(
            "qwen3:0.6b",
            "mlx-community/Qwen3-0.6B-4bit",
            "Qwen/Qwen3-0.6B",
        ),
        ModelAlias(
            "qwen3:1.7b",
            "mlx-community/Qwen3-1.7B-4bit",
            "Qwen/Qwen3-1.7B",
        ),
        ModelAlias(
            "qwen3:4b",
            "mlx-community/Qwen3-4B-4bit",
            "Qwen/Qwen3-4B",
        ),
        ModelAlias(
            "qwen3:8b",
            "mlx-community/Qwen3-8B-4bit",
            "Qwen/Qwen3-8B",
        ),
        ModelAlias(
            "qwen2-vl:2b",
            "mlx-community/Qwen2-VL-2B-Instruct-4bit",
            "Qwen/Qwen2-VL-2B-Instruct",
            "vision",
        ),
        ModelAlias(
            "qwen2.5-vl:3b",
            "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
            "Qwen/Qwen2.5-VL-3B-Instruct",
            "vision",
        ),
        ModelAlias(
            "qwen3-vl:2b",
            "mlx-community/Qwen3-VL-2B-Instruct-4bit",
            "Qwen/Qwen3-VL-2B-Instruct",
            "vision",
        ),
        ModelAlias(
            "qwen3-vl:4b",
            "mlx-community/Qwen3-VL-4B-Instruct-4bit",
            "Qwen/Qwen3-VL-4B-Instruct",
            "vision",
        ),
        ModelAlias(
            "qwen3-vl:8b",
            "mlx-community/Qwen3-VL-8B-Instruct-4bit",
            "Qwen/Qwen3-VL-8B-Instruct",
            "vision",
        ),
        ModelAlias(
            "qwen3.5:0.8b",
            "mlx-community/Qwen3.5-0.8B-MLX-4bit",
            "Qwen/Qwen3.5-0.8B",
            "vision",
        ),
        ModelAlias(
            "qwen3.5:4b",
            "mlx-community/Qwen3.5-4B-MLX-4bit",
            "Qwen/Qwen3.5-4B",
            "vision",
        ),
        ModelAlias(
            "qwen3.5:9b",
            "mlx-community/Qwen3.5-9B-MLX-4bit",
            "Qwen/Qwen3.5-9B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b",
            "mlx-community/Muse-Glimmer-30B-4bit",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-4bit",
            "mlx-community/Muse-Glimmer-30B-4bit",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-5bit",
            "mlx-community/Muse-Glimmer-30B-5bit",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-6bit",
            "mlx-community/Muse-Glimmer-30B-6bit",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-8bit",
            "mlx-community/Muse-Glimmer-30B-8bit",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-bf16",
            "mlx-community/Muse-Glimmer-30B-bf16",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-mxfp4",
            "mlx-community/Muse-Glimmer-30B-mxfp4",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-mxfp8",
            "mlx-community/Muse-Glimmer-30B-mxfp8",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
        ModelAlias(
            "muse-glimmer:30b-nvfp4",
            "mlx-community/Muse-Glimmer-30B-nvfp4",
            "meta-models/Muse-Glimmer-30B",
            "vision",
        ),
    )
}


MODEL_RESOURCE_HINTS = {
    "qwen2.5:0.5b": (0.5, 4.0),
    "qwen2.5:1.5b": (1.0, 4.0),
    "qwen2.5:3b": (1.9, 8.0),
    "qwen2.5:7b": (4.5, 12.0),
    "qwen2.5-coder:3b": (1.9, 8.0),
    "qwen2.5-coder:7b": (4.5, 12.0),
    "llama3.2:1b": (0.8, 4.0),
    "llama3.2:3b": (2.0, 8.0),
    "qwen3:0.6b": (0.5, 4.0),
    "qwen3:1.7b": (1.2, 6.0),
    "qwen3:4b": (2.5, 8.0),
    "qwen3:8b": (5.0, 12.0),
    "qwen2-vl:2b": (1.8, 8.0),
    "qwen2.5-vl:3b": (2.4, 12.0),
    "qwen3-vl:2b": (2.0, 8.0),
    "qwen3-vl:4b": (3.3, 12.0),
    "qwen3-vl:8b": (5.8, 16.0),
    "qwen3.5:0.8b": (0.8, 6.0),
    "qwen3.5:4b": (3.0, 12.0),
    "qwen3.5:9b": (6.2, 16.0),
    "muse-glimmer:30b": (6.0, 32.0),
    "muse-glimmer:30b-4bit": (6.0, 32.0),
    "muse-glimmer:30b-5bit": (7.0, 32.0),
    "muse-glimmer:30b-6bit": (8.0, 36.0),
    "muse-glimmer:30b-8bit": (10.0, 48.0),
    "muse-glimmer:30b-bf16": (30.0, 64.0),
    "muse-glimmer:30b-mxfp4": (7.0, 32.0),
    "muse-glimmer:30b-mxfp8": (10.0, 48.0),
    "muse-glimmer:30b-nvfp4": (9.0, 40.0),
}

RECOMMENDED_MODELS = {
    "qwen2.5:0.5b",
    "qwen2.5:3b",
    "qwen2.5-coder:3b",
    "llama3.2:3b",
    "qwen2.5-vl:3b",
    "qwen3-vl:4b",
    "muse-glimmer:30b",
}

DFLASH_TARGETS = {
    "qwen3:4b": "Qwen/Qwen3-4B",
    "qwen3:8b": "Qwen/Qwen3-8B",
    "qwen3.5:4b": "mlx-community/Qwen3.5-4B-MLX-bf16",
    "qwen3.5:9b": "mlx-community/Qwen3.5-9B-MLX-bf16",
}

DFLASH_ALIASES = {
    alias.name: alias
    for alias in (
        DFlashAlias(
            "qwen3.5:4b-dflash",
            "mlx-community/Qwen3.5-4B-MLX-bf16",
            "z-lab/Qwen3.5-4B-DFlash",
            10.3,
            16.0,
        ),
        DFlashAlias(
            "qwen3.5:9b-dflash",
            "mlx-community/Qwen3.5-9B-MLX-bf16",
            "z-lab/Qwen3.5-9B-DFlash",
            21.1,
            32.0,
        ),
    )
}

MUSE_GLIMMER = OllamaMLXAlias(
    name="muse-glimmer:30b-mlx",
    model="muse-glimmer:30b-mlx",
    display_name="Muse Glimmer 30B (Ollama MLX)",
    source_repository="meta-models/Muse-Glimmer-30B",
    capabilities=("chat", "completion", "vision", "reasoning", "tools"),
    download_size_gb=21.0,
    minimum_memory_gb=32.0,
    context_length=131_072,
)

OLLAMA_MLX_ALIASES = {
    MUSE_GLIMMER.name: MUSE_GLIMMER,
}

MUSE_GLIMMER_CAPABILITIES = ("chat", "completion", "vision", "reasoning", "tools")
MUSE_GLIMMER_CONTEXT_LENGTH = 131_072


def native_mlx_available() -> bool:
    return (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("mlx_lm") is not None
    )


def native_mlx_vlm_available() -> bool:
    return native_mlx_available() and importlib.util.find_spec("mlx_vlm") is not None


def resolve_model(model: str, backend: str = "auto") -> ModelResolution:
    requested = model.strip()
    if not requested:
        raise ValueError("model name cannot be empty")

    path = Path(requested).expanduser()
    image_model = find_image_model(requested)
    if image_model is not None:
        return ModelResolution(
            requested=requested,
            model=image_model.repository,
            backend=IMAGE_BACKEND,
            alias=image_model.name,
        )
    ollama_mlx_alias = OLLAMA_MLX_ALIASES.get(requested.lower())
    if ollama_mlx_alias is not None:
        if backend not in {"auto", "ollama-mlx"}:
            raise ValueError(
                f"model alias {requested!r} requires Ollama's MLX backend, not {backend!r}"
            )
        return ModelResolution(
            requested=requested,
            model=ollama_mlx_alias.model,
            backend="ollama-mlx",
            alias=ollama_mlx_alias.name,
        )
    dflash_alias = DFLASH_ALIASES.get(requested.lower())
    if dflash_alias is not None:
        if backend not in {"auto", "dflash"}:
            raise ValueError(
                f"model alias {requested!r} requires the DFlash backend, not {backend!r}"
            )
        return ModelResolution(
            requested=requested,
            model=dflash_alias.target,
            backend="dflash",
            alias=dflash_alias.name,
        )
    alias = MODEL_ALIASES.get(requested.lower())
    if alias is None:
        selected = select_backend_for_repo(requested, backend)
        return ModelResolution(requested=requested, model=str(path) if path.exists() else requested, backend=selected)

    selected = backend
    if selected == "dflash":
        dflash_target = DFLASH_TARGETS.get(alias.name)
        if dflash_target is None:
            raise ValueError(
                f"model alias {requested!r} is not supported by the DFlash backend; "
                f"supported aliases: {', '.join(sorted(DFLASH_TARGETS))}"
            )
        return ModelResolution(
            requested=requested,
            model=dflash_target,
            backend="dflash",
            alias=alias.name,
        )
    if alias.capability == "vision":
        if selected == "auto":
            selected = "mlx-vlm" if native_mlx_vlm_available() and alias.mlx else "hf-vlm"
        elif selected == "mlx":
            selected = "mlx-vlm"
        elif selected == "hf":
            selected = "hf-vlm"
        if selected not in {"mlx-vlm", "hf-vlm"}:
            raise ValueError(f"vision model alias {requested!r} requires an MLX-VLM or HF-VLM backend")
    else:
        if selected == "auto":
            selected = "mlx" if native_mlx_available() and alias.mlx else "hf"
        if selected not in {"mlx", "hf"}:
            raise ValueError(f"text model alias {requested!r} requires an MLX or HF backend")
    resolved = alias.mlx if selected.startswith("mlx") else alias.hf
    if not resolved:
        raise ValueError(f"model alias {requested!r} is not available for backend {selected!r}")
    return ModelResolution(requested=requested, model=resolved, backend=selected, alias=alias.name)


def select_backend_for_repo(model: str, backend: str = "auto") -> str:
    normalized = model.lower()
    is_vision = looks_like_vision_model(normalized) or cached_model_is_vision(model)
    if backend == "mlx" and is_vision:
        return "mlx-vlm"
    if backend == "hf" and is_vision:
        return "hf-vlm"
    if backend != "auto":
        return backend
    if is_vision:
        is_mlx = (
            normalized.startswith("mlx-community/")
            or "mlx" in normalized
            or Path(model).expanduser().exists()
        )
        return "mlx-vlm" if is_mlx else "hf-vlm"
    if normalized.startswith("mlx-community/") or "mlx" in normalized:
        return "mlx"
    return "hf"


def looks_like_vision_model(model: str) -> bool:
    normalized = model.lower()
    markers = (
        "-vl-",
        "-vl:",
        "vision",
        "llava",
        "pixtral",
        "florence",
        "moondream",
        "muse-glimmer",
    )
    return any(marker in normalized for marker in markers)


# What a model's config said, with the file and its time of change. Every request asks,
# and one look at that time is much cheaper than finding and reading the config again.
_VISION_ANSWERS: dict[tuple[str, ...], tuple[Path, int, bool]] = {}
# A folder can be spelled in endless ways, and requests choose the spelling.
VISION_ANSWERS_KEPT = 256


def cached_model_is_vision(model: str) -> bool:
    # Where configs are looked for is part of the question.
    asked = (model, *(os.environ.get(name, "") for name in HF_CACHE_VARIABLES), str(Path.home()))
    known = _VISION_ANSWERS.get(asked)
    if known is not None:
        config_path, changed, answer = known
        try:
            if config_path.stat().st_mtime_ns == changed:
                return answer
        except OSError:
            pass
    answer, config_path = _config_says_vision(model)
    try:
        if config_path is None:
            raise FileNotFoundError(model)
        changed = config_path.stat().st_mtime_ns
        if len(_VISION_ANSWERS) >= VISION_ANSWERS_KEPT:
            _VISION_ANSWERS.clear()
        _VISION_ANSWERS[asked] = (config_path, changed, answer)
    except OSError:
        _VISION_ANSWERS.pop(asked, None)
    return answer


def _config_says_vision(model: str) -> tuple[bool, Optional[Path]]:
    """Whether the model's config describes a vision model, and which file said so."""
    path = Path(model).expanduser()
    if not path.is_dir():
        # The config alone identifies the architecture. A newer revision can be
        # cached as metadata before its weights, and must keep the same backend.
        cached_path = _cached_snapshot_path(model)
        if cached_path is None:
            return False, None
        path = cached_path
    if not path.is_dir():
        return False, None
    config = _read_optional_json(path / "config.json")
    identity = " ".join(
        [
            str(config.get("model_type") or ""),
            *(str(value) for value in config.get("architectures") or ()),
        ]
    ).lower()
    answer = bool(
        config.get("vision_config")
        or config.get("visual")
        or any(
            marker in identity
            for marker in (
                "vision",
                "vlm",
                "llava",
                "pixtral",
                "mllama",
                "gemma3",
                "gemma4",
                "muse_glimmer",
            )
        )
    )
    return answer, path / "config.json"


def alias_rows() -> list[dict]:
    rows = [MODEL_ALIASES[name].to_dict() for name in sorted(MODEL_ALIASES)]
    rows.extend(
        {
            "name": alias.name,
            "mlx": alias.target,
            "hf": None,
            "capability": "chat",
            "backend": "dflash",
            "draft": alias.draft,
        }
        for alias in DFLASH_ALIASES.values()
    )
    rows.extend(
        {
            "name": alias.name,
            "mlx": alias.model,
            "hf": alias.source_repository,
            "capability": "vision",
            "backend": "ollama-mlx",
            "capabilities": list(alias.capabilities),
        }
        for alias in {item.name: item for item in OLLAMA_MLX_ALIASES.values()}.values()
    )
    return sorted(rows, key=lambda row: str(row["name"]))


def catalog_rows(
    *,
    include_cached_repositories: bool = True,
    cache_dirs: Optional[list[Path]] = None,
) -> list[dict[str, Any]]:
    rows = []
    catalog_repositories = {
        alias.mlx for alias in MODEL_ALIASES.values() if alias.mlx is not None
    }
    catalog_repositories.update(
        repository
        for alias in DFLASH_ALIASES.values()
        for repository in (alias.target, alias.draft)
    )
    for name in sorted(MODEL_ALIASES):
        alias = MODEL_ALIASES[name]
        backend = "mlx-vlm" if alias.capability == "vision" else "mlx"
        cached_path = cached_repo_path(alias.mlx) if alias.mlx else None
        download_size_gb, minimum_memory_gb = MODEL_RESOURCE_HINTS.get(
            name,
            (None, None),
        )
        capabilities = (
            list(MUSE_GLIMMER_CAPABILITIES)
            if name.startswith("muse-glimmer:")
            else ["chat", "vision"]
            if alias.capability == "vision"
            else ["chat", "completion"]
        )
        if alias.capability == "code":
            capabilities.append("code")
        context_length = (
            MUSE_GLIMMER_CONTEXT_LENGTH
            if name.startswith("muse-glimmer:")
            else None
        )
        if cached_path is not None:
            metadata = _snapshot_model_metadata(
                alias.mlx or name,
                backend,
                cached_path,
            )
            for capability in metadata["capabilities"]:
                if capability not in capabilities:
                    capabilities.append(capability)
            context_length = metadata["context_length"] or context_length
        rows.append(
            {
                "name": name,
                "display_name": _display_name(name),
                "repository": alias.mlx,
                "backend": backend,
                "capabilities": capabilities,
                "cached": cached_path is not None,
                "cached_path": str(cached_path) if cached_path is not None else None,
                "recommended": name in RECOMMENDED_MODELS,
                "tested": True,
                "download_size_gb": download_size_gb,
                "disk_size_gb": _directory_size_gb(cached_path),
                "minimum_memory_gb": minimum_memory_gb,
                "context_length": context_length,
                "support": "ready" if backend_available(backend) else "missing_runtime",
                "support_reason": None,
            }
        )
    for alias in {item.name: item for item in OLLAMA_MLX_ALIASES.values()}.values():
        manifest_path = ollama_model_manifest(alias.model)
        runtime_available = backend_available("ollama-mlx")
        rows.append(
            {
                "name": alias.name,
                "display_name": alias.display_name,
                "repository": alias.model,
                "source_repository": alias.source_repository,
                "backend": "ollama-mlx",
                "capabilities": list(alias.capabilities),
                "cached": manifest_path is not None,
                "cached_path": str(manifest_path) if manifest_path is not None else None,
                "recommended": True,
                "tested": True,
                "experimental": False,
                "validation_status": "local_smoke_passed",
                "download_size_gb": alias.download_size_gb,
                "disk_size_gb": _ollama_manifest_size_gb(manifest_path),
                "minimum_memory_gb": alias.minimum_memory_gb,
                "context_length": alias.context_length,
                "support": "ready" if runtime_available else "missing_runtime",
                "support_reason": (
                    None
                    if runtime_available
                    else "Muse Glimmer requires current Ollama on Apple Silicon"
                ),
            }
        )
    for name in sorted(DFLASH_ALIASES):
        alias = DFLASH_ALIASES[name]
        validation_status = (
            "passed_bounded_suite"
            if name == "qwen3.5:4b-dflash"
            else "divergence_observed"
        )
        target_path = cached_repo_path(alias.target)
        draft_path = cached_repo_path(alias.draft)
        cached = target_path is not None and draft_path is not None
        rows.append(
            {
                "name": name,
                "display_name": _display_name(name),
                "repository": alias.target,
                "draft_repository": alias.draft,
                "backend": "dflash",
                "capabilities": ["chat", "completion"],
                "cached": cached,
                "cached_path": str(target_path) if cached else None,
                "recommended": name == "qwen3.5:4b-dflash",
                "tested": True,
                "experimental": name != "qwen3.5:4b-dflash",
                "validation_status": validation_status,
                "download_size_gb": alias.download_size_gb,
                "disk_size_gb": sum(
                    _directory_size_gb(path) or 0.0
                    for path in (target_path, draft_path)
                ),
                "minimum_memory_gb": alias.minimum_memory_gb,
                "support": "ready" if backend_available("dflash") else "missing_runtime",
                "support_reason": None,
            }
        )
    rows.extend(image_catalog_rows())
    if include_cached_repositories:
        rows.extend(
            _cached_repository_rows(
                cache_dirs=cache_dirs,
                excluded_repositories=catalog_repositories,
            )
        )
    for row in rows:
        addon = speed_addon(row["repository"])
        if addon is not None:
            row["speed_addon"] = addon
    return sorted(rows, key=lambda row: str(row["name"]).lower())


def speed_addon(repository: Optional[str]) -> Optional[dict[str, Any]]:
    """Describe the optional draft model that makes a model answer faster."""
    pair = draft_pair_for(repository or "")
    if pair is None:
        return None
    path = cached_repo_path(pair.repository)
    return {
        "repository": pair.repository,
        "license": pair.license,
        "download_size_gb": pair.download_size_gb,
        "cached": path is not None,
        "disk_size_gb": _directory_size_gb(path),
    }


def orphaned_speed_addon(model: str) -> Optional[str]:
    """Return the add-on that nothing on disk uses once this model is deleted."""
    pair = draft_pair_for(model)
    if pair is None:
        return None
    for cache_dir in default_hf_cache_dirs():
        for folder in cache_dir.glob("models--*"):
            other = _repository_id_from_cache_name(folder.name)
            if other and other.lower() != model.lower() and pair.fits(other):
                return None
    return pair.repository


def search_huggingface_models(
    query: str,
    *,
    limit: int = 16,
    timeout: float = 6.0,
) -> list[dict[str, Any]]:
    """Search public MLX-tagged Hub repositories without downloading weights."""
    normalized = " ".join(str(query or "").split())[:100]
    if len(normalized) < 2:
        return []
    bounded_limit = max(1, min(25, int(limit)))
    parameters = urlencode(
        {
            "search": normalized,
            "filter": "mlx",
            "sort": "downloads",
            "direction": -1,
            "limit": bounded_limit,
        }
    )
    request = Request(
        f"https://huggingface.co/api/models?{parameters}",
        headers={
            "Accept": "application/json",
            "User-Agent": "MachBoost model discovery",
        },
    )
    with urlopen(request, timeout=max(1.0, min(float(timeout), 15.0))) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Hugging Face returned an invalid model search response")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        repository = str(item.get("id") or item.get("modelId") or "").strip()
        if not repository or "/" not in repository or repository in seen:
            continue
        seen.add(repository)
        tags = {
            str(tag).strip().lower()
            for tag in item.get("tags") or ()
            if str(tag).strip()
        }
        pipeline = str(item.get("pipeline_tag") or "").strip().lower()
        vision = pipeline in {
            "any-to-any",
            "image-text-to-text",
            "image-to-text",
            "visual-question-answering",
        } or bool(tags & {"vision", "mlx-vlm", "image-text-to-text"})
        capabilities = ["chat", "vision"] if vision else ["chat", "completion"]
        if tags & {"reasoning", "thinking", "chain-of-thought"}:
            capabilities.append("reasoning")
        if tags & {"tool-calling", "tool-use", "function-calling"}:
            capabilities.append("tools")
        cached_path = cached_repo_path(repository)
        rows.append(
            {
                "name": repository,
                "display_name": repository.rsplit("/", 1)[-1],
                "repository": repository,
                "backend": "mlx-vlm" if vision else "mlx",
                "capabilities": capabilities,
                "cached": cached_path is not None,
                "cached_path": str(cached_path) if cached_path is not None else None,
                "recommended": False,
                "tested": False,
                "download_size_gb": None,
                "disk_size_gb": _directory_size_gb(cached_path),
                "minimum_memory_gb": None,
                "context_length": None,
                "support": "unverified",
                "support_reason": "Compatibility is checked before download.",
            }
        )
    return rows


HF_HUB_CACHE_VARIABLES = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")
HF_HOME_VARIABLE = "HF_HOME"
HF_CACHE_VARIABLES = (*HF_HUB_CACHE_VARIABLES, HF_HOME_VARIABLE)


def default_hf_cache_dirs() -> list[Path]:
    candidates: list[Path] = []
    for variable in HF_HUB_CACHE_VARIABLES:
        if value := os.environ.get(variable):
            candidates.append(Path(value).expanduser())
    if value := os.environ.get(HF_HOME_VARIABLE):
        candidates.append(Path(value).expanduser() / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    result: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            result.append(resolved)
            seen.add(resolved)
    return result


def huggingface_repository_cache_dir(repository: str, cache_dir: Path) -> Path:
    """Return the managed Hub cache directory for a repository identifier."""
    pieces = str(repository).strip().split("/")
    if len(pieces) != 2 or any(
        not piece or piece in {".", ".."} or "/" in piece or "\\" in piece
        for piece in pieces
    ):
        raise ValueError(f"invalid Hugging Face repository: {repository!r}")
    root = Path(cache_dir).expanduser().resolve()
    return root / f"models--{pieces[0]}--{pieces[1]}"


def delete_cached_repositories(
    model: str,
    *,
    cache_dirs: Optional[list[Path]] = None,
) -> dict[str, Any]:
    """Delete model weights from managed Hugging Face caches only."""
    requested_path = Path(model).expanduser()
    if requested_path.exists():
        raise ValueError("MachBoost will not delete weights from a user-selected local path")

    repositories = model_repositories(model)
    removed_paths: list[str] = []
    removed_bytes = 0
    roots = cache_dirs or default_hf_cache_dirs()
    for repository in repositories:
        for root in roots:
            repository_dir = huggingface_repository_cache_dir(repository, root)
            if repository_dir.is_dir():
                removed_bytes += _directory_size_bytes(repository_dir)
                shutil.rmtree(repository_dir)
                removed_paths.append(str(repository_dir))
            lock_dir = Path(root).expanduser().resolve() / ".locks" / repository_dir.name
            if lock_dir.is_dir():
                shutil.rmtree(lock_dir)

    return {
        "removed": bool(removed_paths),
        "model": model,
        "repositories": list(repositories),
        "paths": removed_paths,
        "bytes_removed": removed_bytes,
    }


def repository_download_state(
    repository: str,
    files: Sequence[Any],
    *,
    cache_dirs: Optional[list[Path]] = None,
) -> dict[str, Any]:
    """Measure aggregate Hub download progress, including partial Xet shards."""
    rows = list(files)
    repository_dir = _download_repository_dir(repository, rows, cache_dirs=cache_dirs)
    tree = _download_tree(repository_dir, rows)
    total_bytes = 0
    completed_bytes = 0
    completed_files = 0
    active_files: list[str] = []

    for row in rows:
        filename = str(getattr(row, "filename", "") or "")
        file_size = max(0, int(getattr(row, "file_size", 0) or 0))
        total_bytes += file_size
        local_path = Path(str(getattr(row, "local_path", "") or "")).expanduser()
        downloaded = file_size if local_path.is_file() else 0
        metadata = tree.get(filename) if isinstance(tree.get(filename), dict) else {}
        blob_keys = tuple(
            str(value)
            for value in (
                metadata.get("lfs_sha256"),
                metadata.get("blob_id"),
            )
            if value
        )
        if repository_dir is not None and blob_keys:
            blob_dir = repository_dir / "blobs"
            candidates: list[Path] = []
            for key in blob_keys:
                exact = blob_dir / key
                if exact.is_file():
                    candidates.append(exact)
                candidates.extend(blob_dir.glob(f"{key}.*.incomplete"))
            if candidates:
                downloaded = max(
                    downloaded,
                    min(file_size, max(path.stat().st_size for path in candidates)),
                )
        completed_bytes += downloaded
        if file_size == 0 or downloaded >= file_size:
            completed_files += 1
        elif downloaded > 0 and filename:
            active_files.append(filename)

    return {
        "completed": min(total_bytes, completed_bytes),
        "total": total_bytes,
        "files_completed": completed_files,
        "files_total": len(rows),
        "active_files": active_files,
    }


def _download_repository_dir(
    repository: str,
    rows: Sequence[Any],
    *,
    cache_dirs: Optional[list[Path]],
) -> Optional[Path]:
    for row in rows:
        raw_path = str(getattr(row, "local_path", "") or "")
        if not raw_path:
            continue
        local_path = Path(raw_path).expanduser()
        parents = local_path.parents
        if len(parents) >= 3 and parents[1].name == "snapshots":
            return parents[2]
    for root in cache_dirs or default_hf_cache_dirs():
        try:
            candidate = huggingface_repository_cache_dir(repository, root)
        except ValueError:
            return None
        if candidate.exists():
            return candidate
    return None


def _download_tree(
    repository_dir: Optional[Path],
    rows: Sequence[Any],
) -> dict[str, Any]:
    if repository_dir is None:
        return {}
    commits = {
        str(getattr(row, "commit_hash", "") or "")
        for row in rows
        if getattr(row, "commit_hash", None)
    }
    candidates = [repository_dir / "trees" / f"{commit}.json" for commit in commits]
    candidates.extend(sorted((repository_dir / "trees").glob("*.json"), reverse=True))
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            files = payload.get("files") if isinstance(payload, dict) else None
            if isinstance(files, dict):
                return files
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return {}


def _directory_size_bytes(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() and not child.is_symlink():
                total += child.stat().st_size
        except OSError:
            continue
    return total


def _cached_repository_rows(
    *,
    cache_dirs: Optional[list[Path]],
    excluded_repositories: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set(excluded_repositories)
    for cache_dir in cache_dirs or default_hf_cache_dirs():
        if not cache_dir.is_dir():
            continue
        for repository_dir in sorted(cache_dir.glob("models--*")):
            repository = _repository_id_from_cache_name(repository_dir.name)
            if not repository or repository in seen:
                continue
            seen.add(repository)
            backend = select_backend_for_repo(repository)
            if not backend.startswith("mlx"):
                continue
            snapshot = _latest_snapshot(repository_dir)
            if snapshot is None:
                continue
            preflight = _preflight_cached_snapshot(repository, backend, snapshot)
            metadata = _snapshot_model_metadata(repository, backend, snapshot)
            rows.append(
                {
                    "name": repository,
                    "display_name": repository.rsplit("/", 1)[-1],
                    "repository": repository,
                    "backend": backend,
                    "capabilities": metadata["capabilities"],
                    "cached": True,
                    "cached_path": str(snapshot),
                    "recommended": False,
                    "tested": False,
                    "download_size_gb": None,
                    "disk_size_gb": _directory_size_gb(snapshot),
                    "minimum_memory_gb": None,
                    "context_length": metadata["context_length"],
                    "support": "ready" if preflight["supported"] else "unsupported",
                    "support_reason": preflight["reason"],
                }
            )
    return rows


def _repository_id_from_cache_name(name: str) -> Optional[str]:
    if not name.startswith("models--"):
        return None
    pieces = name.removeprefix("models--").split("--")
    if len(pieces) < 2 or any(not piece for piece in pieces):
        return None
    return "/".join(pieces)


def _latest_snapshot(repository_dir: Path) -> Optional[Path]:
    snapshots = repository_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = [
        path
        for path in snapshots.iterdir()
        if path.is_dir()
        and (path / "config.json").is_file()
        and _snapshot_has_weights(path)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime_ns).resolve()


def ollama_show_metadata(repository: str, backend: str) -> dict[str, Any]:
    """Describe a downloaded model with the fields Ollama clients read."""
    snapshot = cached_repo_path(repository)
    config = _read_optional_json(snapshot / "config.json") if snapshot is not None else {}
    capabilities = (
        _snapshot_model_metadata(repository, backend, snapshot, config=config)["capabilities"]
        if snapshot is not None
        else _resolution_capabilities(resolve_model(repository, backend))
    )
    names = {"chat": "completion", "reasoning": "thinking"}
    family = str(config.get("model_type") or "mlx")
    text_config = config.get("text_config")
    text_config = text_config if isinstance(text_config, dict) else config
    model_info: dict[str, Any] = {"general.architecture": family}
    for field, value in (
        ("context_length", _context_length_from_config(config)),
        ("embedding_length", text_config.get("hidden_size")),
        ("block_count", text_config.get("num_hidden_layers")),
    ):
        if value is not None:
            model_info[f"{family}.{field}"] = value
    quantization = config.get("quantization")
    bits = quantization.get("bits") if isinstance(quantization, dict) else None
    return {
        "capabilities": list(dict.fromkeys(names.get(item, item) for item in capabilities)),
        "details": {
            "parent_model": "",
            "format": "safetensors",
            "family": family,
            "families": [family],
            "parameter_size": "",
            "quantization_level": f"{bits}bit" if bits else "",
        },
        "model_info": model_info,
        "template": _snapshot_chat_template(snapshot),
        "parameters": "",
    }


def _snapshot_chat_template(snapshot: Optional[Path]) -> str:
    if snapshot is None:
        return ""
    try:
        return (snapshot / "chat_template.jinja").read_text(encoding="utf-8")
    except OSError:
        template = _read_optional_json(snapshot / "tokenizer_config.json").get("chat_template")
    if isinstance(template, list):
        named = {row.get("name"): row.get("template") for row in template if isinstance(row, dict)}
        template = named.get("default")
    return template if isinstance(template, str) else ""


def _snapshot_model_metadata(
    repository: str,
    backend: str,
    snapshot: Path,
    *,
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    model_config = config or _read_optional_json(snapshot / "config.json")
    tokenizer_config = _read_optional_json(snapshot / "tokenizer_config.json")
    template_path = snapshot / "chat_template.jinja"
    try:
        template = template_path.read_text(encoding="utf-8")
    except OSError:
        template = ""
    metadata_text = json.dumps(
        {
            "response_template": tokenizer_config.get("response_template"),
            "chat_template": tokenizer_config.get("chat_template"),
            "config_chat_template": model_config.get("chat_template"),
            "template_file": template,
        },
        ensure_ascii=True,
        sort_keys=True,
        default=str,
    ).lower()
    return {
        "capabilities": _capabilities_from_model_metadata(
            repository,
            backend,
            model_config,
            metadata_text,
        ),
        "context_length": _context_length_from_config(model_config),
    }


def _read_optional_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _capabilities_from_model_metadata(
    repository: str,
    backend: str,
    config: dict[str, Any],
    metadata_text: str,
) -> list[str]:
    model_type = str(config.get("model_type") or "").lower()
    architectures = " ".join(
        str(value).lower() for value in config.get("architectures") or []
    )
    identity = f"{repository} {model_type} {architectures}".lower()
    vision = bool(
        backend.endswith("-vlm")
        or config.get("vision_config")
        or config.get("visual")
        or any(
            marker in identity
            for marker in (
                "vision",
                "vlm",
                "llava",
                "pixtral",
                "mllama",
                "gemma3",
                "gemma4",
                "muse_glimmer",
            )
        )
    )
    capabilities = ["chat", "vision"] if vision else ["chat", "completion"]

    reasoning_metadata = (
        "reasoning_content",
        "enable_thinking",
        "thinking_budget",
        "<think>",
        "start_thinking",
        "to=self<\\\\|message\\\\|>",
    )
    reasoning_identity = (
        "muse_glimmer",
        "muse-glimmer",
        "qwen3",
        "qwen-3",
        "deepseek-r1",
        "deepseek_r1",
        "reasoner",
    )
    if any(marker in metadata_text for marker in reasoning_metadata) or any(
        marker in identity for marker in reasoning_identity
    ):
        capabilities.append("reasoning")

    tool_metadata = (
        '"tool_calls"',
        "<tool_call>",
        "<|tool_call>",
        "<tool_call|>",
        "atem:invoke",
        "tools is defined",
        "tools |",
        "tools|",
    )
    if any(marker in metadata_text for marker in tool_metadata):
        capabilities.append("tools")
    return capabilities


def _context_length_from_config(config: dict[str, Any]) -> Optional[int]:
    candidates = (
        config.get("max_position_embeddings"),
        config.get("model_max_length"),
        (config.get("text_config") or {}).get("max_position_embeddings")
        if isinstance(config.get("text_config"), dict)
        else None,
        (config.get("language_config") or {}).get("max_position_embeddings")
        if isinstance(config.get("language_config"), dict)
        else None,
    )
    for value in candidates:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if 0 < parsed < 100_000_000:
            return parsed
    return None


def _preflight_cached_snapshot(
    repository: str,
    backend: str,
    snapshot: Path,
) -> dict[str, Any]:
    if not backend_available(backend):
        return {
            "supported": False,
            "reason": f"{backend} runtime is not installed",
        }
    try:
        config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        model_type = str(config.get("model_type") or "").strip().lower()
        if not model_type:
            raise ValueError("config.json does not define model_type")
        _validate_cached_mlx_architecture(config, backend)
    except (ImportError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return {"supported": False, "reason": str(exc)}
    return {
        "supported": True,
        "reason": f"compatible {backend} architecture ({model_type})",
    }


def _validate_cached_mlx_architecture(config: dict[str, Any], backend: str) -> None:
    package = "mlx_vlm" if backend == "mlx-vlm" else "mlx_lm"
    spec = importlib.util.find_spec(package)
    locations = list(spec.submodule_search_locations or ()) if spec is not None else []
    if not locations:
        raise ValueError(f"{package} runtime is not installed")

    package_root = Path(locations[0])
    model_type = str(config["model_type"]).lower()
    model_type = _model_remapping(package_root).get(model_type, model_type)
    if backend == "mlx-vlm" and config.get("dflash_config") is not None:
        model_type += "_dflash"

    candidates = [package_root / "models" / f"{model_type}.py"]
    candidates.append(package_root / "models" / model_type / "__init__.py")
    if backend == "mlx-vlm":
        candidates.append(
            package_root / "speculative" / "drafters" / f"{model_type}.py"
        )
    if not any(candidate.is_file() for candidate in candidates):
        raise ValueError(f"Model type {model_type} not supported")


def _model_remapping(package_root: Path) -> dict[str, str]:
    utils_path = package_root / "utils.py"
    try:
        tree = ast.parse(utils_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "MODEL_REMAPPING"
            for target in node.targets
        ):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (TypeError, ValueError):
            return {}
        if isinstance(value, dict):
            return {
                str(key).lower(): str(mapped).lower()
                for key, mapped in value.items()
            }
    return {}


def _directory_size_gb(path: Optional[Path]) -> Optional[float]:
    if path is None or not path.is_dir():
        return None
    total = 0
    seen_files: set[tuple[int, int]] = set()
    try:
        for item in path.rglob("*"):
            if not item.is_file():
                continue
            stat = item.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen_files:
                continue
            seen_files.add(identity)
            total += stat.st_size
    except OSError:
        return None
    return total / 1_000_000_000


def _snapshot_has_weights(path: Path) -> bool:
    indexes = sorted(path.glob("*.safetensors.index.json"))
    if indexes:
        try:
            referenced = {
                str(filename)
                for index in indexes
                for filename in json.loads(index.read_text(encoding="utf-8"))
                .get("weight_map", {})
                .values()
            }
        except (OSError, TypeError, json.JSONDecodeError):
            return False
        return bool(referenced) and all((path / filename).is_file() for filename in referenced)
    return any(path.glob("*.safetensors"))


def preflight_model(
    model: str,
    backend: str = "auto",
    *,
    allow_network: bool = False,
) -> dict[str, Any]:
    resolution = resolve_model(model, backend)
    result: dict[str, Any] = {
        "requested": resolution.requested,
        "model": resolution.model,
        "backend": resolution.backend,
        "alias": resolution.alias,
        "capabilities": _resolution_capabilities(resolution),
        "runtime_available": backend_available(resolution.backend),
        "cached": False,
        "cached_path": None,
        "model_type": None,
        "context_length": None,
        "supported": False,
        "reason": None,
    }
    if draft_pair_named(resolution.model) is not None:
        available = backend_available("mlx-vlm")
        path = cached_repo_path(resolution.model)
        result.update(
            {
                "backend": "mlx-vlm",
                "capabilities": [],
                "runtime_available": available,
                "cached": path is not None,
                "cached_path": str(path) if path is not None else None,
                "supported": available,
                "reason": "speed add-on" if available else "mlx-vlm runtime is not installed",
            }
        )
        return result
    if resolution.backend == "ollama-mlx":
        manifest_path = ollama_model_manifest(resolution.model)
        result.update(
            {
                "cached": manifest_path is not None,
                "cached_path": str(manifest_path) if manifest_path is not None else None,
                "model_type": "muse_glimmer",
                "supported": result["runtime_available"],
                "reason": (
                    "compatible with Ollama's Apple Silicon MLX engine"
                    if result["runtime_available"]
                    else "Muse Glimmer requires current Ollama on Apple Silicon"
                ),
            }
        )
        return result
    if resolution.backend == IMAGE_BACKEND:
        cached_path = cached_repo_path(resolution.model)
        result.update(
            {
                "cached": cached_path is not None,
                "cached_path": str(cached_path) if cached_path is not None else None,
                "supported": result["runtime_available"],
                "reason": (
                    "compatible"
                    if result["runtime_available"]
                    else "this copy of MachBoost cannot make images"
                ),
            }
        )
        return result
    path = Path(resolution.model).expanduser()
    config_path: Optional[Path] = None
    if path.exists():
        result["cached"] = True
        result["cached_path"] = str(path.resolve())
        config_path = path / "config.json" if path.is_dir() else path
    else:
        cached_path = cached_repo_path(resolution.model)
        if cached_path is not None:
            result["cached"] = True
            result["cached_path"] = str(cached_path)
            config_path = cached_path / "config.json"
        elif allow_network:
            try:
                from huggingface_hub import hf_hub_download

                config_path = Path(
                    hf_hub_download(repo_id=resolution.model, filename="config.json")
                )
            except Exception as exc:
                result["reason"] = f"could not read model config: {exc}"
                return result

    if not result["runtime_available"]:
        result["reason"] = f"{resolution.backend} runtime is not installed"
        return result
    if config_path is None or not config_path.is_file():
        result["reason"] = "model config is not cached; run a network preflight before downloading"
        return result

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_type = str(config.get("model_type") or "").strip().lower()
        if not model_type:
            raise ValueError("config.json does not define model_type")
        result["model_type"] = model_type
        snapshot = config_path.parent
        metadata = _snapshot_model_metadata(
            resolution.model,
            resolution.backend,
            snapshot,
            config=config,
        )
        result["capabilities"] = metadata["capabilities"]
        result["context_length"] = metadata["context_length"]
        _validate_mlx_architecture(
            config,
            resolution.backend,
            model_ref=resolution.model,
        )
    except (ImportError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        result["reason"] = str(exc)
        return result

    result["supported"] = True
    result["reason"] = "compatible"
    return result


def backend_available(backend: str) -> bool:
    if backend == IMAGE_BACKEND:
        return image_runtime_available()
    if backend == "ollama-mlx":
        return (
            platform.system() == "Darwin"
            and platform.machine() == "arm64"
            and ollama_executable() is not None
        )
    if backend == "mlx":
        return native_mlx_available()
    if backend == "mlx-vlm":
        return native_mlx_vlm_available()
    if backend == "dflash":
        return native_mlx_available() and importlib.util.find_spec("dflash_mlx") is not None
    if backend == "hf":
        return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
    return False


def ollama_executable() -> Optional[str]:
    """Locate Ollama from shells, app bundles, and common macOS installs."""
    candidates = [
        os.environ.get("OLLAMA_BINARY"),
        shutil.which("ollama"),
        "/Applications/Ollama.app/Contents/Resources/ollama",
        str(Path.home() / "Applications/Ollama.app/Contents/Resources/ollama"),
        "/opt/homebrew/bin/ollama",
        "/usr/local/bin/ollama",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    return None


def ollama_model_manifest(model: str) -> Optional[Path]:
    normalized = model.strip().lower()
    name, separator, tag = normalized.partition(":")
    if not separator:
        tag = "latest"
    if not name or "/" in name or not tag or "/" in tag:
        return None
    root = Path(os.environ.get("OLLAMA_MODELS", "~/.ollama/models")).expanduser()
    path = root / "manifests" / "registry.ollama.ai" / "library" / name / tag
    return path.resolve() if path.is_file() else None


def ollama_model_bytes(model: str) -> int:
    """Size of an Ollama model's files, or zero when it is not one."""
    size = _ollama_manifest_size_gb(ollama_model_manifest(model))
    return int((size or 0) * 1_000_000_000)


def _ollama_manifest_size_gb(path: Optional[Path]) -> Optional[float]:
    if path is None:
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        layers = manifest.get("layers") or []
        size = sum(int(layer.get("size") or 0) for layer in layers if isinstance(layer, dict))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return size / 1_000_000_000


def _resolution_capabilities(resolution: ModelResolution) -> list[str]:
    if resolution.backend == IMAGE_BACKEND:
        return [IMAGE_CAPABILITY]
    alias = OLLAMA_MLX_ALIASES.get((resolution.alias or resolution.requested).lower())
    if alias is not None:
        return list(alias.capabilities)
    if (resolution.alias or resolution.requested).lower().startswith("muse-glimmer:"):
        return list(MUSE_GLIMMER_CAPABILITIES)
    if resolution.backend.endswith("-vlm"):
        return ["chat", "vision"]
    return ["chat", "completion"]


def cached_repo_path(model: Optional[str]) -> Optional[Path]:
    """Return a local copy of a model that can be loaded without downloading."""
    if not model:
        return None
    path = Path(model).expanduser()
    if path.exists():
        return path.resolve()
    image_model = find_image_model(model)
    if image_model is not None:
        return image_model_path(image_model)
    # An update may have cached only its config so far; an older complete copy
    # still works.
    for snapshot in _cached_snapshots(model):
        if _snapshot_has_weights(snapshot):
            return snapshot.resolve()
    return None


def _cached_snapshot_path(model: str) -> Optional[Path]:
    """Return the current snapshot with a config, even if its weights are absent."""
    return next(iter(_cached_snapshots(model)), None)


def _cached_snapshots(model: str) -> list[Path]:
    """List snapshots that have a config, current revision first, then newest.

    huggingface_hub's own lookup rejects a snapshot when any repository file is
    missing, including ones MachBoost never downloads such as the README.
    """
    ranked: list[tuple[bool, float, Path]] = []
    for cache_dir in default_hf_cache_dirs():
        try:
            repository = huggingface_repository_cache_dir(model, cache_dir)
        except ValueError:
            return []
        try:
            current = (repository / "refs" / "main").read_text(encoding="utf-8").strip()
        except OSError:
            current = ""
        try:
            for item in (repository / "snapshots").iterdir():
                if (item / "config.json").is_file():
                    ranked.append((item.name != current, -item.stat().st_mtime, item))
        except OSError:
            continue
    return [item for _, _, item in sorted(ranked)]


def _validate_mlx_architecture(
    config: dict[str, Any],
    backend: str,
    *,
    model_ref: Optional[str] = None,
) -> None:
    model_type = str(config["model_type"]).lower()
    if backend in {"mlx", "dflash"}:
        from mlx_lm.utils import MODEL_REMAPPING

        mapped = MODEL_REMAPPING.get(model_type, model_type)
        module = importlib.import_module(f"mlx_lm.models.{mapped}")
        if not hasattr(module, "Model") or not hasattr(module, "ModelArgs"):
            raise ValueError(f"Model type {mapped} is missing MLX model classes")
        if backend == "dflash":
            from dflash_mlx.runtime.registry import resolve_model_support_spec

            model_name = str(model_ref or config.get("name_or_path") or "")
            if resolve_model_support_spec(model_name) is None:
                raise ValueError(
                    "model is not in the installed DFlash target registry; pass a supported Qwen or Gemma target"
                )
        return
    if backend == "mlx-vlm":
        from mlx_vlm.utils import get_model_and_args

        get_model_and_args(config)
        return
    raise ValueError(f"desktop runtime does not support backend {backend!r}")


def _display_name(alias: str) -> str:
    family, _, size = alias.partition(":")
    if family == "muse-glimmer":
        return f"Muse Glimmer {size.upper()}".strip()
    family = family.replace("qwen", "Qwen").replace("llama", "Llama ")
    return f"{family} {size.upper()}".strip()


def model_targets(model: str) -> set[str]:
    requested = model.strip()
    image_model = find_image_model(requested)
    if image_model is not None:
        return {image_model.repository}
    ollama_mlx_alias = OLLAMA_MLX_ALIASES.get(requested.lower())
    if ollama_mlx_alias is not None:
        return {ollama_mlx_alias.model}
    dflash_alias = DFLASH_ALIASES.get(requested.lower())
    if dflash_alias is not None:
        return {dflash_alias.target}
    alias = MODEL_ALIASES.get(requested.lower())
    if alias is None:
        return {str(Path(requested).expanduser()) if Path(requested).expanduser().exists() else requested}
    return {target for target in (alias.mlx, alias.hf) if target}


def model_repositories(model: str, backend: str = "auto") -> tuple[str, ...]:
    """Return every repository required to load a model selection."""
    requested = model.strip()
    ollama_mlx_alias = OLLAMA_MLX_ALIASES.get(requested.lower())
    if ollama_mlx_alias is not None:
        if backend not in {"auto", "ollama-mlx"}:
            resolve_model(requested, backend)
        return (ollama_mlx_alias.model,)
    dflash_alias = DFLASH_ALIASES.get(requested.lower())
    if dflash_alias is not None:
        if backend not in {"auto", "dflash"}:
            resolve_model(requested, backend)
        return (dflash_alias.target, dflash_alias.draft)
    return (resolve_model(requested, backend).model,)
