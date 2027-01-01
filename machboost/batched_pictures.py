"""Let replies to pictures share a batch with other replies.

A batch is given tokens, and a picture is not made of tokens. So the part of a prompt that
holds pictures is read on its own, into the same kind of memory that the batch keeps for
each reply. Everything after it is text, which the batch reads and answers as usual.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

# Model types whose replies were checked to be the same as when they are made alone.
PICTURE_BATCH_TYPES = frozenset({"gemma4"})


@dataclass(frozen=True)
class PicturePrompt:
    tokens: tuple[int, ...]
    # Where the text after the last picture starts.
    text_start: int
    # Reads this many tokens from the start, and returns the memory of them.
    read: Callable[[int], list[Any]]

    def split(self, tail: int) -> int:
        """How much to read here: the pictures, and the text that a next turn repeats."""
        return min(len(self.tokens) - 1, max(self.text_start, len(self.tokens) - tail))


def picture_prompt(model: Any, inputs: Mapping[str, Any]) -> Optional[PicturePrompt]:
    """What mlx-vlm prepared for a prompt, or None if a batch cannot go on from it."""
    tokens = tuple(int(token) for token in inputs["input_ids"].flatten().tolist())
    media = _media_tokens(model.config)
    last = max((index for index, token in enumerate(tokens) if token in media), default=-1)
    if last < 0 or last + 1 >= len(tokens):
        return None
    return PicturePrompt(tokens, last + 1, lambda count: _read(model, inputs, count))


def picture_key(images: Iterable[Any]) -> str:
    """Tells pictures apart, which look the same in the tokens of a prompt."""
    digest = hashlib.sha256()
    for image in images:
        path = Path(str(image))
        content = path.read_bytes() if path.is_absolute() and path.is_file() else str(image).encode()
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def _read(model: Any, inputs: Mapping[str, Any], count: int) -> list[Any]:
    import mlx.core as mx

    ids = inputs["input_ids"]
    others = {
        name: value
        for name, value in inputs.items()
        if name not in {"input_ids", "pixel_values", "mask", "prompt_cache_state", "apc_manager"}
    }
    embedded = model.get_input_embeddings(
        ids, inputs["pixel_values"], mask=inputs.get("mask"), **others
    )
    described = {**others, **embedded.to_dict()}
    embeddings = described.pop("inputs_embeds")
    cache = model.language_model.make_cache()
    model.language_model(
        ids[:, :count],
        inputs_embeds=embeddings[:, :count],
        cache=cache,
        logits_to_keep=1,
        **{
            name: _first(value, count, ids.shape[1])
            for name, value in described.items()
            if value is not None
        },
    )
    mx.eval([layer.state for layer in cache])
    return cache


def _first(value: Any, count: int, length: int) -> Any:
    """The part of a value that belongs to the first tokens, if it has one for each."""
    shape = getattr(value, "shape", ())
    return value[:, :count] if len(shape) >= 2 and shape[1] == length else value


def _media_tokens(config: Any) -> set[int]:
    names = ("image_token_id", "image_token_index", "video_token_id", "audio_token_id")
    found: Sequence[Any] = [getattr(config, name, None) for name in names]
    return {int(token) for token in found if token is not None}
