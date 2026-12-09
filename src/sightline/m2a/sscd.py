"""SSCD copy detection, vectorised (DECISIONS/0070).

SSCD (Pizzi et al., 2022) maps an image to a unit descriptor; near-copies score a
cosine close to 1. 0046 fixes the threshold at 0.95. Every image is embedded once,
and each corpus image's best match against a benchmark is one chunked matrix
product, instead of one model call per (corpus, benchmark) pair.

Preprocessing follows the SSCD README's ``small_288`` transform [S]: resize the
short side to 288 (bilinear), then ImageNet normalisation.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sightline.io import file_sha256

SHORT_SIDE = 288
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def preprocess(image: Image.Image) -> torch.Tensor:
    width, height = image.size
    scale = SHORT_SIDE / min(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    pixels = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR))
    x = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float() / 255.0
    return (x - MEAN) / STD


def _load(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return preprocess(image)


class SscdEmbedder:
    def __init__(self, model: torch.nn.Module, device: str = "cpu") -> None:
        self.device = device
        self.model = model.eval().to(device)

    @classmethod
    def load(cls, path: Path, sha256: str, device: str = "cpu") -> SscdEmbedder:
        """The TorchScript model, after its file hash matches the pinned one."""

        digest = file_sha256(path)
        if digest != sha256:
            raise ValueError(f"{path}: SHA-256 {digest} is not the pinned {sha256}")
        return cls(torch.jit.load(str(path), map_location="cpu"), device)

    def embed(self, paths: Sequence[Path], workers: int = 8) -> torch.Tensor:
        """``(n, d)`` unit descriptors, one image per forward (sizes differ).

        Decoding and resizing run on ``workers`` threads ahead of the model, so a GPU
        is not left waiting on the CPU.
        """

        rows = []
        with ThreadPoolExecutor(workers) as pool, torch.no_grad():
            for x in pool.map(_load, paths):
                rows.append(self.model(x.unsqueeze(0).to(self.device)).float().cpu())
        if not rows:
            return torch.empty(0, 0)
        return torch.nn.functional.normalize(torch.cat(rows), dim=1)


def best_matches(
    queries: torch.Tensor, references: torch.Tensor, chunk: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each query's highest cosine against ``references`` and that reference's index."""

    if len(references) == 0:
        return torch.zeros(len(queries)), torch.full((len(queries),), -1, dtype=torch.long)
    scores, index = [], []
    for start in range(0, len(queries), chunk):
        best = (queries[start : start + chunk] @ references.T).max(dim=1)
        scores.append(best.values)
        index.append(best.indices)
    return torch.cat(scores), torch.cat(index)
