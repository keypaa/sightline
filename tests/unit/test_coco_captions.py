"""The replication's caption data (DECISIONS/0096): split, gate set and online batches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from sightline.config import ReaderConfig
from sightline.data import coco_captions as cc
from sightline.objective import IGNORE_INDEX
from sightline.reader import Reader, load_tokenizer

MODEL_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "Qwen3-1.7B"


def index(n: int) -> list[dict]:
    return [{"row": i, "captions": [f" cap {i}.{c} " for c in range(5)]} for i in range(n)]


def test_split_is_the_snapshots_image_disjoint_split() -> None:
    idx = index(260)
    train = cc.train_pairs(idx, n_images=10)
    val = cc.val_pairs(idx)
    assert {p.row for p in train} == set(range(200, 210))
    assert {p.row for p in val} == set(range(200))
    assert len(train) == 50 and train[0].caption == "cap 200.0"


def test_a_short_caption_list_falls_back_to_the_first() -> None:
    record = {"row": 0, "captions": ["only one"]}
    assert cc.caption(record, 3) == "only one"


def test_gate_set_takes_the_first_32_at_the_commonest_token_count() -> None:
    idx = index(200)
    tokens = {r: (280 if r % 3 else 266) for r in range(200)}
    pairs, n = cc.gate_set(idx, tokens.__getitem__)
    assert n == 280
    assert len(pairs) == 32
    assert [p.row for p in pairs[:3]] == [1, 2, 4]
    assert pairs[0].caption == "cap 1.0"


class FakeTower:
    width = 4

    def cpu_inputs(self, image):
        n = image.size[0]  # the test images encode their token count as their width
        return torch.zeros(n, 3), torch.tensor([[1, 2, 2 * n]])

    def n_visual_tokens(self, grid):
        _, h, w = grid[0].tolist()
        return (h // 2) * (w // 2)

    def encode_inputs(self, pixel_values, grid):
        return torch.full((self.n_visual_tokens(grid), self.width), float(pixel_values.shape[0]))


@pytest.mark.skipif(not (MODEL_ROOT / "config.json").exists(), reason="no Qwen3 tokenizer")
def test_online_batches_have_ragged_counts_and_answer_only_labels(tmp_path) -> None:
    (tmp_path / "images").mkdir()
    for row, width in [(0, 2), (1, 3)]:
        Image.new("RGB", (width, 5)).save(cc.image_path(tmp_path, row))
    cfg = ReaderConfig(local_dir=str(MODEL_ROOT), prompt_format="vision_markers")
    reader = Reader(load_tokenizer(cfg), cfg)
    pairs = [cc.Pair(0, "A cat."), cc.Pair(1, "Two dogs.")]
    batches = cc.CaptionBatches(reader, FakeTower(), pairs, tmp_path, micro_batch=2, workers=2)
    batch = batches[0]
    assert batch.counts == (2, 3)
    assert batch.features.shape == (5, 4)
    placeholders = (batch.input_ids == reader.placeholder_id).sum(dim=1).tolist()
    assert placeholders == [2, 3]
    supervised = batch.labels[batch.labels != IGNORE_INDEX]
    assert reader.tok.decode(supervised).count("<|im_end|>") == 2
    assert json.dumps(len(batches)) == "1"
