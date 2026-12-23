"""Models that make images. They load apart from the ones that hold conversations."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import platform
from typing import Any, Optional

IMAGE_BACKEND = "mflux"
IMAGE_CAPABILITY = "image"
GIGABYTE = 1_000_000_000


@dataclass(frozen=True)
class ImageModel:
    name: str
    display_name: str
    repository: str
    # A fixed version, because these weights come from a community conversion.
    revision: str
    # The folders that must be complete before the model can load.
    parts: tuple[str, ...]
    download_size_gb: float
    minimum_memory_gb: float
    # The most it was measured to use, at the largest size this server allows.
    working_memory_gb: float
    steps: int

    @property
    def working_bytes(self) -> int:
        return int(self.working_memory_gb * GIGABYTE)


IMAGE_MODELS = {
    model.name: model
    for model in (
        ImageModel(
            name="z-image-turbo",
            display_name="Z-Image Turbo",
            repository="deepsweet/Z-Image-Turbo-6B-MLX-Q4",
            revision="f4ddfcec21b9aab1b0e72c3da877d392234f3fbb",
            parts=("text_encoder", "tokenizer", "transformer", "vae"),
            download_size_gb=5.9,
            minimum_memory_gb=24.0,
            working_memory_gb=9.5,
            # Eight steps took 60% longer and looked no better.
            steps=5,
        ),
    )
}


def find_image_model(name: str) -> Optional[ImageModel]:
    """Look a model up by its short name or its repository."""
    wanted = name.strip().lower()
    return next(
        (
            model
            for model in IMAGE_MODELS.values()
            if wanted in (model.name, model.repository.lower())
        ),
        None,
    )


def image_runtime_available() -> bool:
    return (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("mflux") is not None
    )


def image_model_path(model: ImageModel) -> Optional[Path]:
    """The downloaded model, or None until every file it needs is there."""
    from .models import default_hf_cache_dirs, huggingface_repository_cache_dir

    for root in default_hf_cache_dirs():
        repository = huggingface_repository_cache_dir(model.repository, root)
        snapshot = repository / "snapshots" / model.revision
        if all(_is_complete(snapshot / part) for part in model.parts):
            return snapshot.resolve()
    return None


def _is_complete(part: Path) -> bool:
    if part.name == "tokenizer":
        return (part / "tokenizer.json").is_file()
    try:
        index = json.loads((part / "model.safetensors.index.json").read_text(encoding="utf-8"))
        files = set(index["weight_map"].values())
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False
    return bool(files) and all((part / str(name)).is_file() for name in files)


def image_model_bytes(name: str) -> int:
    """The memory an image model needs while it works, or zero when it is not one."""
    model = find_image_model(name)
    return model.working_bytes if model is not None else 0


def image_catalog_rows() -> list[dict[str, Any]]:
    from .models import _directory_size_gb

    rows = []
    for model in IMAGE_MODELS.values():
        path = image_model_path(model)
        ready = image_runtime_available()
        rows.append(
            {
                "name": model.name,
                "display_name": model.display_name,
                "repository": model.repository,
                "backend": IMAGE_BACKEND,
                "capabilities": [IMAGE_CAPABILITY],
                "cached": path is not None,
                "cached_path": str(path) if path is not None else None,
                "recommended": False,
                "tested": True,
                "download_size_gb": model.download_size_gb,
                "disk_size_gb": _directory_size_gb(path),
                "minimum_memory_gb": model.minimum_memory_gb,
                "context_length": None,
                "support": "ready" if ready else "missing_runtime",
                "support_reason": None if ready else "This copy of MachBoost cannot make images",
            }
        )
    return rows


def installed_image_model() -> Optional[ImageModel]:
    """The model to use when none is named."""
    if not image_runtime_available():
        return None
    return next(
        (model for model in IMAGE_MODELS.values() if image_model_path(model) is not None), None
    )


def is_image_row(row: dict[str, Any]) -> bool:
    return row.get("backend") == IMAGE_BACKEND
