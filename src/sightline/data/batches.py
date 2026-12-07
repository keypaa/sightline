"""Datasets by name, and training batches built through the reader's own template."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sightline.data.m1_synthetic import generate_m1_dataset
from sightline.data.synthetic import generate_dataset
from sightline.objective import IGNORE_INDEX
from sightline.reader import Reader
from sightline.train import Batch


@dataclass(frozen=True)
class TaskExample:
    """A data example with the task name the G1 evaluation groups by."""

    task: str
    question: str
    answer: str
    image: object


@dataclass(frozen=True)
class Overfit:
    """G0: the same 32 scenes are trained on and evaluated on, by design."""

    train: list[TaskExample]

    @property
    def test(self) -> list[TaskExample]:
        return self.train


def g0_synthetic(seed: int) -> Overfit:
    scenes = generate_dataset(seed=seed)
    return Overfit([TaskExample("color", e.question, e.answer, e.image) for e in scenes])


DATASETS = {"m1_synthetic": generate_m1_dataset, "g0_synthetic": g0_synthetic}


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


def _left_pad(rows: list[torch.Tensor], width: int, value: int) -> torch.Tensor:
    return torch.cat([F.pad(row, (width - row.shape[1], 0), value=value) for row in rows], dim=0)


def merge(part: list[Batch], pad_id: int) -> Batch:
    """Stack single examples; pad on the left only when lengths differ.

    Left padding keeps every answer at the end of its row, which is where the
    trainer's logit trimming looks. Equal lengths (all of M1) take no mask at all.
    """

    lengths = {b.input_ids.shape[1] for b in part}
    width = max(lengths)
    input_ids = _left_pad([b.input_ids for b in part], width, pad_id)
    labels = _left_pad([b.labels for b in part], width, IGNORE_INDEX)
    mask = None
    if len(lengths) > 1:
        mask = _left_pad([torch.ones_like(b.input_ids) for b in part], width, 0)
    return Batch(
        input_ids,
        torch.cat([b.features for b in part], dim=0),
        labels,
        attention_mask=mask,
        n_supervised=int((labels != IGNORE_INDEX).sum(dim=1).max()) if len(labels) else 0,
    )


def build_batches(reader: Reader, examples, features: torch.Tensor, device, micro_batch: int):
    """Micro-batches of ``micro_batch`` examples, in order."""

    singles = [
        example_batch(reader, e, features[i : i + 1], device) for i, e in enumerate(examples)
    ]
    pad_id = reader.tok.pad_token_id
    return [
        merge(singles[i : i + micro_batch], pad_id) for i in range(0, len(singles), micro_batch)
    ]
