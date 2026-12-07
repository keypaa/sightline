"""A tiny Qwen3 reader, batches and trainer shared by the trainer tests."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from sightline.projector import Projector
from sightline.train import Batch, Trainer

VOCAB = 128
HIDDEN = 32
PLACEHOLDER = 5


def tiny_model() -> AutoModelForCausalLM:
    cfg = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return AutoModelForCausalLM.from_config(cfg).eval()


def make_batches(seed: int, n_micro: int, micro_batch: int = 4, seq_len: int = 6) -> list[Batch]:
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(n_micro):
        input_ids = torch.randint(0, VOCAB, (micro_batch, seq_len), generator=generator)
        input_ids[input_ids == PLACEHOLDER] = 0
        input_ids[:, 2] = PLACEHOLDER
        features = torch.randn(micro_batch, 1, HIDDEN, generator=generator)
        labels = input_ids.clone()
        labels[:, :3] = -100
        batches.append(Batch(input_ids, features, labels))
    return batches


def make_trainer(model: AutoModelForCausalLM, batches: list[Batch]) -> Trainer:
    torch.manual_seed(123)
    projector = Projector(input_width=HIDDEN, reader_width=HIDDEN)
    return Trainer(
        model,
        projector,
        batches,
        micro_batches_per_step=2,
        base_lr=1e-3,
        warmup_steps=5,
        max_steps=110,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
    )
