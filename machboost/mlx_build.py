"""Use the MLX build made for this Mac's macOS.

MLX includes its kernels for the M5's Neural Accelerators only in the build for
macOS 26.2 and later; they read long prompts about 2.7 times faster. The app also
supports older systems, so its runtime carries both builds of the same version.
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import sys
from typing import Optional


# Written next to the bundled Python by scripts/build_macos_runtime.sh.
MODERN_BUILD_FOLDER = "mlx-macos26"
MODERN_MACOS = (26, 2)
# Set to 1 to stay on the build for older systems.
COMPATIBLE_BUILD_ENV = "MACHBOOST_COMPATIBLE_MLX"


def modern_build(runtime: Path, macos: str) -> Optional[Path]:
    """Return the newer build's folder when it exists and this system can run it."""
    folder = runtime / MODERN_BUILD_FOLDER
    version = tuple(int(part) for part in macos.split(".")[:2] if part.isdigit())
    if version < MODERN_MACOS or not (folder / "mlx" / "lib" / "mlx.metallib").is_file():
        return None
    return folder


def select_mlx_build() -> None:
    """Put the best build first on the import path. Call before importing MLX."""
    if "mlx.core" in sys.modules or os.environ.get(COMPATIBLE_BUILD_ENV) == "1":
        return
    folder = modern_build(Path(sys.prefix).parent, platform.mac_ver()[0])
    if folder is not None and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
