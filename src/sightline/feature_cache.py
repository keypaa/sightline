"""Tower features on disk: encode each image once, read rows back memory-mapped.

The tower is frozen and deterministic, so its output for an image never changes
(DECISIONS/0071). Encoding once removes the tower from every training step, and
keeping the features on disk keeps a 16k-image split (about 38 GB for K2.6) out of
host and GPU memory.

Layout of a cache directory:
- ``features-NNNNN.safetensors``: one ``features`` tensor, ``(n, tokens, width)``;
- ``index.json``: the tower key, the shape, and ``sha256 -> [shard, row]``.

The index is written last, so an interrupted build leaves no index and is rebuilt.
A cache built by another tower, revision, canvas or dtype is refused, never mixed.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "index.json"

Item = tuple[str, Callable[[], Image.Image]]
Encode = Callable[[list[Image.Image]], torch.Tensor]


class FeatureCacheError(RuntimeError):
    pass


def _shard_name(number: int) -> str:
    return f"features-{number:05d}.safetensors"


class FeatureCache:
    def __init__(self, root: Path, key: dict[str, Any]) -> None:
        self.root = Path(root)
        index_path = self.root / INDEX
        if not index_path.exists():
            raise FeatureCacheError(f"no feature cache at {self.root}")
        index = json.loads(index_path.read_text())
        if index["key"] != key:
            raise FeatureCacheError(f"cache was built by another tower: {index['key']} != {key}")
        self.key = key
        self.tokens, self.width = index["tokens"], index["width"]
        self.items: dict[str, list[int]] = index["items"]
        self._handles: dict[int, Any] = {}

    @classmethod
    def build(
        cls,
        root: Path,
        key: dict[str, Any],
        items: Sequence[Item],
        encode: Encode,
        shard_size: int = 512,
    ) -> FeatureCache:
        """Encode every item into ``root``, or reuse a complete cache already there."""

        root = Path(root)
        if (root / INDEX).exists():
            cache = cls(root, key)
            missing = [sha for sha, _ in items if sha not in cache.items]
            if missing:
                raise FeatureCacheError(
                    f"{len(missing)} images not in the cache, e.g. {missing[0]}"
                )
            return cache
        root.mkdir(parents=True, exist_ok=True)
        unique = list(dict(items).items())
        index: dict[str, list[int]] = {}
        shape = None
        for number, start in enumerate(range(0, len(unique), shard_size)):
            part = unique[start : start + shard_size]
            features = encode([load() for _, load in part]).contiguous().cpu()
            shape = tuple(features.shape[1:])
            save_file({"features": features}, str(root / _shard_name(number)))
            index.update({sha: [number, row] for row, (sha, _) in enumerate(part)})
        tokens, width = shape if shape else (0, 0)
        payload = {"key": key, "tokens": tokens, "width": width, "items": index}
        (root / INDEX).write_text(json.dumps(payload))
        return cls(root, key)

    def _shard(self, number: int):
        if number not in self._handles:
            self._handles[number] = safe_open(str(self.root / _shard_name(number)), "pt")
        return self._handles[number]

    def get(self, shas: Sequence[str]) -> torch.Tensor:
        """``(len(shas), tokens, width)`` features, in the order asked."""

        rows = []
        for sha in shas:
            if sha not in self.items:
                raise FeatureCacheError(f"image {sha} is not in the cache at {self.root}")
            number, row = self.items[sha]
            rows.append(self._shard(number).get_slice("features")[row : row + 1])
        return torch.cat(rows, dim=0)
