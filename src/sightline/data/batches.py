"""Datasets by name, and training batches built through the reader's own template."""

from __future__ import annotations

import torch

from sightline.data.m1_synthetic import generate_m1_dataset
from sightline.objective import IGNORE_INDEX
from sightline.reader import Reader
from sightline.train import Batch

DATASETS = {"m1_synthetic": generate_m1_dataset}


def load_dataset(name: str, seed: int):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return DATASETS[name](seed=seed)


def example_batch(reader: Reader, example, features: torch.Tensor, device) -> Batch:
    """One example: prompt with one placeholder per visual token, loss on the answer only."""

    prompt_ids = reader.prompt_ids(example.question, features.shape[1], device)
    answer_ids = reader.answer_ids(example.answer, device)
    input_ids = torch.cat([prompt_ids, answer_ids], dim=1)
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[:, prompt_ids.shape[1] :] = answer_ids
    return Batch(input_ids, features, labels)


def merge(part: list[Batch]) -> Batch:
    labels = torch.cat([b.labels for b in part], dim=0)
    return Batch(
        torch.cat([b.input_ids for b in part], dim=0),
        torch.cat([b.features for b in part], dim=0),
        labels,
        n_supervised=int((labels != IGNORE_INDEX).sum(dim=1).max()) if len(labels) else 0,
    )


def build_batches(reader: Reader, examples, features: torch.Tensor, device, micro_batch: int):
    """Micro-batches of ``micro_batch`` examples, in order.

    Examples in one micro-batch must tokenize to the same length; the M1 templates do.
    """

    singles = [
        example_batch(reader, e, features[i : i + 1], device) for i, e in enumerate(examples)
    ]
    return [merge(singles[i : i + micro_batch]) for i in range(0, len(singles), micro_batch)]
