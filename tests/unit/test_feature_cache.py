"""The on-disk tower-feature cache (DECISIONS/0071): encode once, read back bit-identical."""

from __future__ import annotations

import json

import pytest
import torch
from PIL import Image

from sightline.feature_cache import FeatureCache, FeatureCacheError

KEY = {"tower": "k26", "revision": "7eb5002f", "canvas": 448, "dtype": "bfloat16"}


def fake_encode(images):
    """Deterministic per image: the features are a function of the pixel value."""

    rows = [torch.full((4, 6), float(image.getpixel((0, 0))[0])) for image in images]
    return torch.stack(rows).to(torch.bfloat16)


def items(n: int):
    return [(f"sha{i:03d}", lambda i=i: Image.new("RGB", (8, 8), (i, 0, 0))) for i in range(n)]


def test_features_read_back_bit_identical_across_shards(tmp_path) -> None:
    cache = FeatureCache.build(tmp_path, KEY, items(7), fake_encode, shard_size=3)
    assert sorted(p.name for p in tmp_path.glob("features-*.safetensors")) == [
        "features-00000.safetensors",
        "features-00001.safetensors",
        "features-00002.safetensors",
    ]
    got = cache.get(["sha005", "sha000", "sha005"])
    assert got.dtype == torch.bfloat16
    assert got.shape == (3, 4, 6)
    assert torch.equal(got[0], torch.full((4, 6), 5.0).bfloat16())
    assert torch.equal(got[1], torch.full((4, 6), 0.0).bfloat16())
    reopened = FeatureCache(tmp_path, KEY)
    assert torch.equal(reopened.get(["sha006"]), cache.get(["sha006"]))


def test_index_records_the_tower_and_the_shape(tmp_path) -> None:
    FeatureCache.build(tmp_path, KEY, items(2), fake_encode, shard_size=8)
    index = json.loads((tmp_path / "index.json").read_text())
    assert index["key"] == KEY
    assert (index["tokens"], index["width"]) == (4, 6)
    assert set(index["items"]) == {"sha000", "sha001"}


def test_a_cache_from_another_tower_is_refused(tmp_path) -> None:
    FeatureCache.build(tmp_path, KEY, items(2), fake_encode)
    with pytest.raises(FeatureCacheError, match="tower"):
        FeatureCache(tmp_path, dict(KEY, revision="other"))


def test_build_reuses_a_complete_cache_and_never_reencodes(tmp_path) -> None:
    FeatureCache.build(tmp_path, KEY, items(3), fake_encode)

    def refuse(images):
        raise AssertionError("re-encoded")

    cache = FeatureCache.build(tmp_path, KEY, items(3), refuse)
    assert cache.get(["sha002"]).shape == (1, 4, 6)


def test_a_missing_image_is_an_error_not_a_zero_row(tmp_path) -> None:
    cache = FeatureCache.build(tmp_path, KEY, items(2), fake_encode)
    with pytest.raises(FeatureCacheError, match="sha999"):
        cache.get(["sha999"])


def test_an_incomplete_cache_is_refused_by_build(tmp_path) -> None:
    FeatureCache.build(tmp_path, KEY, items(2), fake_encode)
    with pytest.raises(FeatureCacheError, match="not in the cache"):
        FeatureCache.build(tmp_path, KEY, items(3), fake_encode)
