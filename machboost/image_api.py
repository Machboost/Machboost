"""The OpenAI image route: `POST /v1/images/generations`."""

from __future__ import annotations

import base64
import time
from typing import Any, Optional

from .image_engine import ImageRequest, parse_size
from .image_rules import WordRules, check
from .image_service import ImageProgress, MadeImage

IMAGES_PATH = "/v1/images/generations"
# Accepted because clients always send them, but one answer covers every value.
FIXED_FIELDS = {
    "response_format": ("b64_json", "images are returned as b64_json; this server hosts no files"),
    "output_format": ("png", "images are returned as png"),
    "background": ("auto", "images always have a background"),
}


def image_request(payload: dict[str, Any]) -> ImageRequest:
    for name, (supported, problem) in FIXED_FIELDS.items():
        if payload.get(name) not in (None, supported, *(("opaque",) if name == "background" else ())):
            raise ValueError(f"{name}: {problem}")
    width, height = parse_size(payload.get("size"))
    count = payload.get("n")
    return ImageRequest(
        prompt=payload.get("prompt"),
        width=width,
        height=height,
        count=1 if count is None else count,
        steps=payload.get("steps"),
        seed=payload.get("seed"),
    )


def image_item(image: MadeImage) -> dict[str, Any]:
    return {
        "b64_json": base64.b64encode(image.png).decode("ascii"),
        "seed": image.seed,
        "seconds": image.seconds,
    }


def handle_images(handler: Any, payload: dict[str, Any], request_id: str) -> None:
    """Answer one request. Refusals and limits are errors before any stream starts."""
    images = handler.server.images
    request = image_request(payload).checked(images.limits)
    check(request.prompt, WordRules())
    chosen = images.choose(_optional_text(payload, "model"))

    def run(**callbacks: Any) -> list[MadeImage]:
        class Result:
            """Carries the images through the shared request accounting."""

        result = Result()

        def work(cancel_event: Any) -> Result:
            result.images = images.make(
                request,
                model=chosen.name,
                tenant=handler.principal.id,
                cancel_event=cancel_event,
                **callbacks,
            )
            return result

        return handler.run_traced_operation(
            request_id, "image", chosen.name, work, input_data=request.prompt
        ).images

    shape = {"size": f"{request.width}x{request.height}", "output_format": "png"}
    if not payload.get("stream"):
        made = run()
        handler.send_json(
            {
                "created": int(time.time()),
                "id": request_id,
                "model": chosen.name,
                **shape,
                "data": [image_item(image) for image in made],
            }
        )
        return

    lines = "application/x-ndjson" in handler.headers.get("Accept", "")
    handler.start_stream("application/x-ndjson" if lines else "text/event-stream")

    def send(event: dict[str, Any]) -> None:
        handler.write_json_line(event) if lines else handler.write_named_sse(event["type"], event)

    def on_progress(progress: ImageProgress) -> None:
        send(
            {
                "type": "image_generation.progress",
                "id": request_id,
                "index": progress.index,
                "count": progress.count,
                "step": progress.step,
                "steps": progress.steps,
            },
        )

    def on_image(index: int, image: MadeImage) -> None:
        send(
            {
                "type": "image_generation.completed",
                "id": request_id,
                "created_at": int(time.time()),
                "index": index,
                **shape,
                **image_item(image),
            },
        )

    try:
        run(on_progress=on_progress, on_image=on_image)
    except (BrokenPipeError, ConnectionResetError):
        raise
    except Exception as exc:
        # The status line is already sent, so the stream has to carry the problem.
        causes = (exc, exc.__cause__)
        code = next(
            filter(None, (getattr(item, name, None) for item in causes for name in ("code", "reason"))),
            "image_failed",
        )
        send({"type": "error", "error": {"message": str(exc), "code": code}})


def _optional_text(payload: dict[str, Any], name: str) -> Optional[str]:
    value = payload.get(name)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    return (value or "").strip() or None
