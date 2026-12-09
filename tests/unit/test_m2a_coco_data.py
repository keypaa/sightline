"""The m2a_coco training data (DECISIONS/0071): manifest split -> cached features -> rows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from sightline.config import DataConfig, ReaderConfig, TowerConfig
from sightline.data.conversations import ConversationBatches, load_split, tower_key
from sightline.feature_cache import FeatureCache
from sightline.m2a.images import content_hash
from sightline.objective import IGNORE_INDEX
from sightline.reader import Reader, load_tokenizer

MODEL_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "Qwen3-1.7B"
needs_tokenizer = pytest.mark.skipif(
    not (MODEL_ROOT / "tokenizer.json").exists(), reason="Qwen3-1.7B tokenizer not downloaded"
)


def write_split(root: Path, images: Path, n: int) -> None:
    images.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        name = f"{i:012d}.jpg"
        Image.new("RGB", (64 + i, 48), (i * 20, 0, 0)).save(images / name)
        rows.append(
            {
                "id": i,
                "file_name": name,
                "sha256": content_hash(images / name),
                "parsed": True,
                "messages": [
                    {"role": "user", "content": f"Question {i}?"},
                    {"role": "assistant", "content": f"Answer {i}."},
                ]
                + (
                    [{"role": "user", "content": "More?"}, {"role": "assistant", "content": "Yes."}]
                    if i % 2
                    else []
                ),
            }
        )
    (root / "split_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def data_cfg(tmp_path: Path, **overrides) -> DataConfig:
    return DataConfig(
        name="m2a_coco",
        root=str(tmp_path / "corpus"),
        images_dir=str(tmp_path / "images"),
        features_dir=str(tmp_path / "features"),
        **overrides,
    )


def test_load_split_reads_rows_and_checks_image_hashes(tmp_path) -> None:
    write_split(tmp_path / "corpus", tmp_path / "images", 4)
    conversations = load_split(data_cfg(tmp_path))
    assert [c.id for c in conversations] == [0, 1, 2, 3]
    assert len(conversations[1].messages) == 4
    assert conversations[0].image().size == (64, 48)


def test_limit_takes_the_first_rows_of_the_split(tmp_path) -> None:
    write_split(tmp_path / "corpus", tmp_path / "images", 4)
    assert [c.id for c in load_split(data_cfg(tmp_path, limit=2))] == [0, 1]


def test_a_changed_image_is_refused(tmp_path) -> None:
    write_split(tmp_path / "corpus", tmp_path / "images", 2)
    Image.new("RGB", (8, 8)).save(tmp_path / "images" / "000000000001.jpg")
    conversations = load_split(data_cfg(tmp_path))
    with pytest.raises(ValueError, match="SHA-256"):
        conversations[1].image()


def test_tower_key_names_what_made_the_features() -> None:
    key = tower_key(TowerConfig(name="k26", revision="abc", canvas=448, dtype="bfloat16"))
    assert key == {"tower": "k26", "revision": "abc", "canvas": 448, "dtype": "bfloat16"}


@needs_tokenizer
def test_batches_carry_cached_features_and_assistant_labels(tmp_path) -> None:
    write_split(tmp_path / "corpus", tmp_path / "images", 5)
    conversations = load_split(data_cfg(tmp_path))
    cfg = ReaderConfig(local_dir=str(MODEL_ROOT))
    reader = Reader(load_tokenizer(cfg), cfg)

    def encode(images):
        return torch.stack([torch.full((3, 4), float(im.getpixel((10, 24))[0])) for im in images])

    cache = FeatureCache.build(
        tmp_path / "features", {"k": 1}, [(c.sha256, c.image) for c in conversations], encode
    )
    batches = ConversationBatches(reader, conversations, cache, "cpu", micro_batch=2, seed=0)
    assert len(batches) == 3
    seen = []
    for batch in batches:
        assert batch.features.shape[1:] == (3, 4)
        assert int((batch.input_ids == reader.placeholder_id).sum()) == 3 * len(batch.features)
        assert bool((batch.labels[batch.input_ids == reader.placeholder_id] == IGNORE_INDEX).all())
        assert batch.n_supervised >= 1
        seen += [int(f[0, 0]) for f in batch.features]
    assert sorted(seen) == sorted(int(cache.get([c.sha256])[0, 0, 0]) for c in conversations)


@needs_tokenizer
def test_the_order_depends_on_the_seed_and_nothing_else(tmp_path) -> None:
    write_split(tmp_path / "corpus", tmp_path / "images", 6)
    conversations = load_split(data_cfg(tmp_path))
    cfg = ReaderConfig(local_dir=str(MODEL_ROOT))
    reader = Reader(load_tokenizer(cfg), cfg)
    cache = FeatureCache.build(
        tmp_path / "features",
        {"k": 1},
        [(c.sha256, c.image) for c in conversations],
        lambda ims: torch.zeros(len(ims), 1, 2),
    )

    def order(seed):
        return ConversationBatches(reader, conversations, cache, "cpu", 2, seed).order

    assert order(0) == order(0)
    assert order(0) != order(1)
    assert sorted(order(1)) == list(range(6))
