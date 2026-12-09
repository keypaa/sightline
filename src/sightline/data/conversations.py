"""Real-image conversations for M2a (DECISIONS/0071): one row per conversation.

``load_split`` reads a split file written by ``build_m2a.py manifest``. Each image is
checked against the SHA-256 the manifest recorded before the tower ever sees it.
``ConversationBatches`` builds micro-batches on demand: token ids and labels are
built once on the host, and the features come from the on-disk ``FeatureCache``, so
no split is ever held in memory as features.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from sightline.config import DataConfig, TowerConfig
from sightline.data.batches import merge
from sightline.feature_cache import FeatureCache
from sightline.io import read_jsonl
from sightline.m2a.images import content_hash
from sightline.reader import Reader
from sightline.train import Batch


@dataclass(frozen=True)
class Conversation:
    id: int
    sha256: str
    path: Path
    messages: list[dict[str, str]]

    def image(self) -> Image.Image:
        digest = content_hash(self.path)
        if digest != self.sha256:
            raise ValueError(f"{self.path}: SHA-256 {digest} is not the manifest's {self.sha256}")
        with Image.open(self.path) as image:
            return image.convert("RGB")


def load_split(cfg: DataConfig, split: str | None = None) -> list[Conversation]:
    """The rows of ``split_<split>.jsonl`` in file order, the first ``cfg.limit`` if set."""

    if cfg.root is None:
        raise ValueError("data.root must name the M2a corpus directory")
    rows = read_jsonl(Path(cfg.root) / f"split_{split or cfg.split}.jsonl")
    rows = rows[: cfg.limit] if cfg.limit is not None else rows
    images = Path(cfg.images_dir)
    return [
        Conversation(row["id"], row["sha256"], images / row["file_name"], row["messages"])
        for row in rows
    ]


def cache_name(cfg: DataConfig) -> str:
    """One cache per split and limit, so a 32-row overfit cache never stands in for a split."""

    return cfg.split if cfg.limit is None else f"{cfg.split}-first{cfg.limit}"


def tower_key(cfg: TowerConfig) -> dict[str, Any]:
    """What made a feature cache; a cache with another key is refused."""

    return {"tower": cfg.name, "revision": cfg.revision, "canvas": cfg.canvas, "dtype": cfg.dtype}


class ConversationBatches(Sequence):
    """Micro-batches of whole conversations, in an order fixed by ``seed``."""

    def __init__(
        self,
        reader: Reader,
        conversations: list[Conversation],
        cache: FeatureCache,
        device,
        micro_batch: int,
        seed: int,
    ) -> None:
        self.cache, self.device, self.pad_id = cache, device, reader.tok.pad_token_id
        self.order = list(range(len(conversations)))
        random.Random(seed).shuffle(self.order)
        self.rows = [
            (c.sha256, *reader.conversation_ids(c.messages, cache.tokens, "cpu"))
            for c in conversations
        ]
        self.groups = [
            self.order[i : i + micro_batch] for i in range(0, len(self.order), micro_batch)
        ]

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> Batch:
        singles = []
        for row in self.groups[index]:
            sha, ids, labels = self.rows[row]
            features = self.cache.get([sha]).to(self.device)
            singles.append(Batch(ids.to(self.device), features, labels.to(self.device)))
        return merge(singles, self.pad_id)


def conversation_session(cfg, reader: Reader, tower, device) -> tuple[Any, ConversationBatches]:
    """The training split, its feature cache (built on first use) and its batches."""

    conversations = load_split(cfg.data)
    cache = FeatureCache.build(
        Path(cfg.data.features_dir) / cache_name(cfg.data),
        tower_key(cfg.tower),
        [(c.sha256, c.image) for c in conversations],
        lambda images: torch.cat([tower.encode([image]).cpu() for image in images]),
    )
    batches = ConversationBatches(
        reader, conversations, cache, device, cfg.training.micro_batch, cfg.training.seed
    )
    return SplitData(conversations), batches


@dataclass(frozen=True)
class SplitData:
    """The loaded training split; M2a has no G1 tasks, so there is no test here (Phase 8)."""

    train: list[Conversation]
