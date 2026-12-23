"""`machboost image`: make pictures from the terminal, and see what can make them."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
from typing import Any, Callable, Optional, TextIO

from .client import MachBoostAPIError, ensure_server
from .image_api import IMAGES_PATH
from .image_engine import SHAPES
from .image_models import image_catalog_rows

DEFAULT_FILE = "image.png"


def add_image_command(subcommands: Any, add_connection: Callable[..., None]) -> None:
    image = subcommands.add_parser(
        "image", help="Make a picture, or list the image models when no description is given."
    )
    image.add_argument("prompt", nargs="?", help="What the picture shows.")
    image.add_argument("--model", help="Defaults to the image model you downloaded.")
    image.add_argument(
        "--size", default="square", help=f"{', '.join(SHAPES)}, or a size such as 1024x768."
    )
    image.add_argument("--count", type=int, default=1)
    image.add_argument("--steps", type=int)
    image.add_argument("--seed", type=int, help="Repeat a picture with the seed it was made with.")
    image.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_FILE), metavar="FILE")
    image.add_argument("--json", action="store_true", help="List image models as JSON.")
    add_connection(image)


def run_image(
    args: argparse.Namespace,
    *,
    output_stream: Optional[TextIO] = None,
    error_stream: Optional[TextIO] = None,
) -> int:
    output = output_stream or sys.stdout
    errors = error_stream or sys.stderr
    if not args.prompt:
        return _list_models(args.json, output)
    try:
        files = _files(args.output.expanduser(), args.count)
        client, _ = ensure_server(args.endpoint, timeout=args.timeout)
        print("making the picture; this can take a minute...", file=errors)
        answer = client.post(
            IMAGES_PATH,
            {
                "prompt": args.prompt,
                "model": args.model,
                "size": args.size,
                "n": args.count,
                "steps": args.steps,
                "seed": args.seed,
            },
        )
        for file, item in zip(files, answer["data"]):
            with file.open("xb") as target:
                target.write(base64.b64decode(item["b64_json"]))
            print(f"saved {file} (seed {item['seed']}, {item['seconds']} s)", file=output)
        return 0
    except KeyboardInterrupt:
        # Closing the connection also stops the work on the server.
        print("stopped", file=errors)
        return 130
    except (MachBoostAPIError, OSError, ValueError) as exc:
        print(f"machboost image error: {exc}", file=errors)
        return 2


def _files(file: Path, count: int) -> list[Path]:
    """Name the files before any work starts, and never replace one."""
    files = [
        file if index == 0 else file.with_stem(f"{file.stem}-{index + 1}")
        for index in range(max(1, count))
    ]
    for item in files:
        if item.exists():
            raise ValueError(f"{item} already exists; choose another name with --output")
    return files


def _list_models(as_json: bool, output: TextIO) -> int:
    rows = image_catalog_rows()
    if as_json:
        print(json.dumps(rows, indent=2), file=output)
        return 0
    print_image_models(rows, output)
    return 0


def print_image_models(rows: list[dict[str, Any]], output: TextIO) -> None:
    for row in rows:
        state = "downloaded" if row["cached"] else f"machboost pull {row['name']}"
        print(
            f"  {row['name']:<22} {row['download_size_gb']} GB, "
            f"needs a Mac with {row['minimum_memory_gb']:.0f} GB: {state}",
            file=output,
        )
        if row["support_reason"]:
            print(f"      {row['support_reason']}", file=output)
