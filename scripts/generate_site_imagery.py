#!/usr/bin/env python3
"""Generate the website's classical illustrations with a Gemini image model.

The API key is read from the GEMINI_API_KEY environment variable and is never
written to disk. Each prompt produces one raw image in --raw-dir; when `cwebp`
is installed the image is also converted to an optimized WebP in --out-dir.

    set -a; . ./.env.imagegen; set +a
    python3 scripts/generate_site_imagery.py --only hero
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

API_ROOT = os.environ.get(
    "GEMINI_API_ROOT", "https://generativelanguage.googleapis.com/v1beta"
)
DEFAULT_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-nano-banana-3")
REPO_ROOT = Path(__file__).resolve().parent.parent

STYLE = (
    "Painted in the manner of an Italian Renaissance fresco fused with "
    "photoreal carved white Carrara marble sculpture. Deep malachite and "
    "verdigris green dominate the background, with warm ivory marble, soft daylight, "
    "subtle gilded accents, fine craquelure texture, and rich museum-quality "
    "detail. Any modern computers are plain brushed-aluminium silver; their "
    "lids and bezels are completely blank, with no emblem, fruit shape, or "
    "branding of any kind. Absolutely no text, letters, numbers, logos, "
    "watermarks, signatures, or user-interface writing anywhere in the image. "
    "No real or recognisable people."
)

# name -> (aspect ratio, WebP width, scene)
PROMPTS: dict[str, tuple[str, int, str]] = {
    "hero": (
        "16:9",
        2000,
        "A grand marble portico whose rear walls are painted a saturated deep "
        "malachite green, beneath a pale sage sky. A seated marble "
        "philosopher in a draped toga gestures toward a slim open silver "
        "laptop resting on a carved plinth; its screen glows softly. Around "
        "him, a semicircle of marble students lean in to watch. A frieze of "
        "classical statues lines the upper wall. Wide cinematic composition "
        "with the lower third calm enough to sit behind a page edge.",
    ),
    "scholars": (
        "3:4",
        900,
        "Four marble scholars in flowing robes crowd around a single open "
        "silver laptop on a stone table, one pointing at the softly glowing "
        "screen, scrolls and an hourglass beside them, deep green fresco wall "
        "behind.",
    ),
    "forge": (
        "3:4",
        900,
        "A Renaissance fresco of a classical forge: muscular marble smiths "
        "with hammers shape a luminous square silicon chip on an anvil, warm "
        "sparks rising against a deep verdigris-green vaulted ceiling.",
    ),
    "messenger": (
        "3:4",
        900,
        "A dynamic marble statue of a winged-sandalled messenger god in mid "
        "stride, holding aloft a small glowing square microchip like a "
        "torch, a silver cable trailing from his hand, olive-green hills and "
        "distant temples behind.",
    ),
    "council": (
        "3:4",
        900,
        "A circular marble council chamber where robed marble figures sit on "
        "tiered stone benches, all turned toward a single compact silver "
        "desktop computer on a central pedestal, thin silver cables running "
        "from it to laptops on their laps.",
    ),
    "observatory": (
        "3:4",
        900,
        "A domed Renaissance library-observatory painted deep malachite green with "
        "golden stars; instead of books, its carved shelves hold neat rows of "
        "small silver computers with tiny status lights, a marble astronomer "
        "studying them with a brass instrument.",
    ),
    "rotunda": (
        "4:3",
        1400,
        "A sunlit classical rotunda with columns and a coffered dome open to "
        "a pale sage-green sky. A marble orator on a raised step presents an "
        "open silver laptop to an attentive seated audience of marble "
        "figures in togas.",
    ),
}


CLEANUP = (
    "Edit this painting. Repaint the back of every laptop lid and every "
    "monitor as smooth, completely blank brushed aluminium, removing every "
    "emblem, fruit shape, or mark. Change nothing else: keep the composition, "
    "figures, lighting, colours, and aspect ratio identical. No text."
)


def image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def generate(
    name: str, aspect: str, scene: str, model: str, key: str,
    source: bytes | None = None,
) -> bytes:
    parts: list[dict] = [{"text": CLEANUP if source else f"{scene}\n\n{STYLE}"}]
    if source:
        parts.append({"inlineData": {
            "mimeType": image_mime(source),
            "data": base64.b64encode(source).decode(),
        }})
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect},
        },
    }
    request = urllib.request.Request(
        f"{API_ROOT}/models/{model}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise RuntimeError(f"{name}: HTTP {error.code}: {detail}") from None
    for candidate in payload.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return base64.b64decode(inline["data"])
    raise RuntimeError(f"{name}: response contained no image")


def to_webp(source: Path, target: Path, width: int, quality: int) -> None:
    subprocess.run(
        ["cwebp", "-quiet", "-q", str(quality), "-resize", str(width), "0",
         "-metadata", "none", str(source), "-o", str(target)],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", choices=sorted(PROMPTS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "tmp" / "site-imagery")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "site" / "assets")
    parser.add_argument("--prefix", default="machboost-classical-")
    parser.add_argument("--quality", type=int, default=78)
    parser.add_argument(
        "--clean", action="store_true",
        help="edit existing raw images to blank any device emblems",
    )
    args = parser.parse_args()

    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        print("GEMINI_API_KEY is not set", file=sys.stderr)
        return 2
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    can_convert = shutil.which("cwebp") is not None
    failures = 0
    for name in args.only or PROMPTS:
        aspect, width, scene = PROMPTS[name]
        raw = args.raw_dir / f"{name}.img"
        source = raw.read_bytes() if args.clean and raw.exists() else None
        if args.clean and source is None:
            print(f"{name}: no raw image to clean", file=sys.stderr)
            failures += 1
            continue
        try:
            image = generate(name, aspect, scene, args.model, key, source)
        except RuntimeError as error:
            print(error, file=sys.stderr)
            failures += 1
            continue
        raw.write_bytes(image)
        if can_convert:
            target = args.out_dir / f"{args.prefix}{name}.webp"
            to_webp(raw, target, width, args.quality)
            print(f"{name}: {target} ({target.stat().st_size // 1024} KB)")
        else:
            print(f"{name}: {raw} (install cwebp to convert)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
