"""Greedy generation from ids or spliced ``inputs_embeds``.

``generate(inputs_embeds=...)`` uses the provided embeddings once and the KV
cache for the rest; it returns only the new tokens. ``generate_new_tokens``
normalises the ids path to return only the new tokens too.
"""

from __future__ import annotations

from typing import Protocol

import torch

from sightline.backbone import splice


class GenerationModel(Protocol):
    def generate(self, *args, **kwargs) -> torch.Tensor: ...


def generate_new_tokens(
    model: GenerationModel,
    *,
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    max_new_tokens: int,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """Greedy-decode and return only the newly generated tokens."""

    if inputs_embeds is not None:
        return model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_cache,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
    if input_ids is None:
        raise ValueError("provide input_ids or inputs_embeds")

    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=use_cache,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
    return generated[:, input_ids.shape[1] :]


def generate_with_image(
    reader, projector, prompt_ids: torch.Tensor, features: torch.Tensor, max_new_tokens: int
) -> str:
    """Project the tower features, splice them over the placeholders, decode greedily.

    The one path from image features to text: G1 evaluation and ``SightlineVLM``
    both call it, so the shipped model answers exactly as it was evaluated.
    """

    with torch.no_grad():
        visual = projector(features.float())
        embeds = splice(prompt_ids, visual, reader.placeholder_id, reader.embedding)
        generated = generate_new_tokens(
            reader.model,
            inputs_embeds=embeds,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=max_new_tokens,
            eos_token_id=reader.tok.eos_token_id,
            pad_token_id=reader.tok.pad_token_id,
        )
    return reader.decode(generated[0])
