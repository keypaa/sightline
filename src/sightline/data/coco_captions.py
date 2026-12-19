"""The replication's caption data and its online batches (DECISIONS/0096).

``tools/build_coco_captions.py`` stages ``lmms-lab/COCO-Caption`` val on the box as
``images/<row>.jpg`` plus ``index.jsonl``, in the snapshot's row order. The split
is the snapshot's: images [0, 200) are validation, the next 40,000 train, each with
its 5 captions. Batches are built when the trainer asks for them: images decode in
worker threads one batch ahead, the tower encodes on the GPU under ``no_grad``, and
each row has its own visual-token count, as the snapshot trains.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from PIL import Image

from sightline.data.batches import merge
from sightline.objective import IGNORE_INDEX
from sightline.train import Batch

QUESTION = "Describe this image in one sentence."
N_VAL_IMAGES = 200
N_TRAIN_IMAGES = 40000
N_GATE = 32


@dataclass(frozen=True)
class Pair:
    row: int
    caption: str


def load_index(root: str | Path) -> list[dict]:
    lines = (Path(root) / "index.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line]


def caption(record: dict, c: int) -> str:
    """The snapshot's rule: caption c, or the first when an image has fewer."""

    captions = record["captions"]
    return str(captions[c] if c < len(captions) else captions[0]).strip()


def pairs_of(records: list[dict]) -> list[Pair]:
    return [Pair(r["row"], caption(r, c)) for r in records for c in range(5)]


def train_pairs(index: list[dict], n_images: int | None = None) -> list[Pair]:
    return pairs_of(index[N_VAL_IMAGES : N_VAL_IMAGES + (n_images or N_TRAIN_IMAGES)])


def val_pairs(index: list[dict]) -> list[Pair]:
    return pairs_of(index[:N_VAL_IMAGES])


def gate_set(index: list[dict], tokens_of) -> tuple[list[Pair], int]:
    """The snapshot's held-out 32: caption 0 of each val image, at the commonest token count."""

    records = index[:N_VAL_IMAGES]
    counts = [tokens_of(r["row"]) for r in records]
    common = Counter(counts).most_common(1)[0][0]
    chosen = [r for r, n in zip(records, counts, strict=True) if n == common][:N_GATE]
    return [Pair(r["row"], caption(r, 0)) for r in chosen], common


def image_path(root: str | Path, row: int) -> Path:
    return Path(root) / "images" / f"{row:05d}.jpg"


def open_image(root: str | Path, row: int) -> Image.Image:
    with Image.open(image_path(root, row)) as image:
        return image.convert("RGB")


def caption_rows(reader, pairs: list[Pair], counts: list[int]) -> Batch:
    """Prompt and caption ids for each pair, left-padded; features are filled in later."""

    singles = []
    for pair, n in zip(pairs, counts, strict=True):
        prompt = reader.prompt_ids(QUESTION, n, "cpu")
        answer = reader.answer_ids(pair.caption, "cpu")
        ids = torch.cat([prompt, answer], dim=1)
        labels = torch.full_like(ids, IGNORE_INDEX)
        labels[:, prompt.shape[1] :] = answer
        # A zero-width placeholder: merge concatenates features, filled in on the GPU.
        singles.append(Batch(ids, torch.empty(n, 0), labels))
    return replace(merge(singles, reader.tok.pad_token_id), counts=tuple(counts))


class CaptionBatches(Sequence):
    """Micro-batches of ``micro_batch`` pairs in a fixed order, encoded when indexed."""

    def __init__(self, reader, tower, pairs: list[Pair], root, micro_batch: int, workers=8):
        self.reader, self.tower, self.pairs, self.root = reader, tower, pairs, root
        self.micro_batch = micro_batch
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.pending: dict[int, list] = {}

    def __len__(self) -> int:
        return len(self.pairs) // self.micro_batch

    def chunk(self, index: int) -> list[Pair]:
        start = index * self.micro_batch
        return self.pairs[start : start + self.micro_batch]

    def _host(self, pair: Pair):
        return self.tower.cpu_inputs(open_image(self.root, pair.row))

    def _submit(self, index: int) -> None:
        if index not in self.pending:
            self.pending[index] = [self.pool.submit(self._host, p) for p in self.chunk(index)]

    def __getitem__(self, index: int) -> Batch:
        self._submit(index)
        futures = self.pending.pop(index)
        self._submit((index + 1) % len(self))
        inputs = [f.result() for f in futures]
        counts = [self.tower.n_visual_tokens(grid) for _, grid in inputs]
        rows = caption_rows(self.reader, self.chunk(index), counts)
        features = torch.cat([self.tower.encode_inputs(pv, grid) for pv, grid in inputs])
        return replace(rows, features=features)


@dataclass(frozen=True)
class CaptionData:
    index: list[dict]
    root: str


def caption_session(cfg, reader, tower, device) -> tuple[CaptionData, CaptionBatches]:
    """The dataset and its batches: train pairs shuffled once with the training seed."""

    index = load_index(cfg.data.root)
    pairs = train_pairs(index, cfg.data.limit)
    random.Random(cfg.training.seed).shuffle(pairs)
    batches = CaptionBatches(reader, tower, pairs, cfg.data.root, cfg.training.micro_batch)
    return CaptionData(index, cfg.data.root), batches
