"""SSCD similarity, vectorised (DECISIONS/0070): embed every image once, then cosine maxima."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from sightline.m2a.sscd import SscdEmbedder, best_matches, preprocess


class Stub(torch.nn.Module):
    """A descriptor made from the mean colour, so equal colours mean cosine 1."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3)) + 3.0


def image(tmp_path: Path, name: str, colour, size=(40, 30)) -> Path:
    path = tmp_path / name
    Image.new("RGB", size, colour).save(path)
    return path


def test_preprocess_resizes_the_short_side_and_normalises(tmp_path) -> None:
    x = preprocess(Image.new("RGB", (600, 300), (124, 116, 104)))
    assert x.shape == (3, 288, 576)
    assert x.abs().max() < 0.02  # the ImageNet mean colour normalises to about 0


def test_descriptors_are_unit_length(tmp_path) -> None:
    paths = [image(tmp_path, f"{i}.png", (i * 40, 10, 200)) for i in range(5)]
    emb = SscdEmbedder(Stub()).embed(paths, workers=2)
    assert emb.shape == (5, 3)
    assert torch.allclose(emb.norm(dim=1), torch.ones(5))


def test_best_matches_equals_brute_force() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.nn.functional.normalize(torch.randn(23, 8, generator=g), dim=1)
    b = torch.nn.functional.normalize(torch.randn(31, 8, generator=g), dim=1)
    scores, index = best_matches(a, b, chunk=5)
    brute = a @ b.T
    assert torch.allclose(scores, brute.max(dim=1).values)
    assert torch.equal(index, brute.argmax(dim=1))


def test_best_matches_against_nothing_scores_zero() -> None:
    scores, index = best_matches(torch.ones(3, 4), torch.empty(0, 4))
    assert scores.tolist() == [0.0, 0.0, 0.0]
    assert index.tolist() == [-1, -1, -1]


def test_a_model_file_with_the_wrong_hash_is_refused(tmp_path) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(b"not the model")
    with pytest.raises(ValueError, match="SHA-256"):
        SscdEmbedder.load(path, sha256="0" * 64)
