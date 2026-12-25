"""Start a reply in the pass that reads the end of its prompt.

mlx-lm reads a prompt up to its last token, and then runs the model once more on that
token to score the first token of the reply. Reading the last token with the rest saves
that run. Only one position of each prompt is scored then, so the model's output layer,
its largest, is given just those positions.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, NamedTuple, Optional, Protocol, Sequence


class PromptEnd(Protocol):
    """Reads the last part of prompts and starts their replies."""

    def read(self, prompts: Any, chunks: Sequence[list[int]], ending: Sequence[int]) -> Any:
        """Read a chunk for each prompt. Return scores for the first token of the rows
        in ``ending``, whose chunks end with their prompt's last token."""

    def start(self, prompts: Any, scores: Any, last_tokens: Sequence[int]) -> Any:
        """Turn prompts that are read to the end into replies that have their scores."""


class OutputLayer(NamedTuple):
    """Where a model turns its hidden states into scores for every token."""

    owner: Any
    name: str


def find_output_layer(model: Any) -> Optional[OutputLayer]:
    """Find the model's output layer, if it is built in one of the usual ways."""
    model = getattr(model, "_language_model", model)
    if callable(getattr(model, "lm_head", None)):
        return OutputLayer(model, "lm_head")
    embedding = getattr(getattr(model, "model", None), "embed_tokens", None)
    if callable(getattr(embedding, "as_linear", None)):
        return OutputLayer(embedding, "as_linear")
    return None


class SinglePassEnd:
    """Score first tokens in the pass that reads the prompts' last tokens."""

    # Reads of fewer tokens than this leave MLX's unused buffers alone.
    POOL_TRIM_TOKENS = 2048

    def __init__(self, generate: Any, model: Any, layer: OutputLayer) -> None:
        self._generate = generate
        self._mx = generate.mx
        self._model = model
        self._layer = layer

    def read(self, prompts: Any, chunks: Sequence[list[int]], ending: Sequence[int]) -> Any:
        mx = self._mx
        finishing = set(ending)
        for row, (kept, chunk) in enumerate(zip(prompts.tokens, chunks)):
            # A reply's first step adds the last token itself.
            kept += chunk[:-1] if row in finishing else chunk
        lengths = [len(chunk) for chunk in chunks]
        longest = max(lengths)
        padding = [longest - length for length in lengths]
        padded = max(padding) > 0
        if padded:
            tokens = self._generate._right_pad_prompts(list(chunks), max_length=longest)
            for layer in prompts.prompt_cache:
                layer.prepare(lengths=lengths, right_padding=padding)
        else:
            tokens = mx.array(chunks)
        last = mx.array([max(length - 1, 0) for length in lengths])
        with self._only(last):
            scores = self._model(tokens, cache=prompts.prompt_cache)
        if scores.shape[1] != 1:
            raise ValueError("the model did not use its output layer as expected")
        mx.eval(scores, [layer.state for layer in prompts.prompt_cache])
        if padded:
            for layer in prompts.prompt_cache:
                layer.finalize()
            mx.eval([layer.state for layer in prompts.prompt_cache])
        if sum(lengths) >= self.POOL_TRIM_TOKENS:
            mx.clear_cache()
        return scores[mx.array(list(ending)), 0]

    def start(self, prompts: Any, scores: Any, last_tokens: Sequence[int]) -> Any:
        replies = self._generate.GenerationBatch(
            _Scored(scores[:, None, :]),
            prompts.uids,
            self._mx.array(last_tokens),
            prompts.prompt_cache,
            prompts.tokens,
            prompts.samplers,
            prompts.fallback_sampler,
            prompts.logits_processors,
            prompts.state_machines,
            prompts.max_tokens,
        )
        replies.model = self._model
        return replies

    @contextmanager
    def _only(self, positions: Any) -> Iterator[None]:
        """Give the output layer one position of each row instead of all of them."""
        owner, name = self._layer
        original = getattr(owner, name)
        mx = self._mx

        def scored(hidden: Any, *args: Any, **options: Any) -> Any:
            rows = mx.arange(hidden.shape[0])
            return original(hidden[rows, positions][:, None, :], *args, **options)

        # An attribute of its own takes precedence over the layer the model was built with.
        object.__setattr__(owner, name, scored)
        try:
            yield
        finally:
            object.__delattr__(owner, name)


class _Scored:
    """Stands in for the model in a reply's first step, which only needs the scores."""

    def __init__(self, scores: Any) -> None:
        self._scores = scores

    def __call__(self, inputs: Any, cache: Any = None) -> Any:
        return self._scores


def single_pass_end(generate: Any, model: Any) -> Optional[PromptEnd]:
    """A reader for this model, or None if its output layer was not found."""
    layer = find_output_layer(model)
    return None if layer is None else SinglePassEnd(generate, model, layer)
