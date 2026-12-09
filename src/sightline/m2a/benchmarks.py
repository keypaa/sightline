"""BLINK and MMMU-Pro images from their pinned parquet files (DECISIONS/0070).

Every image column is a struct with a ``bytes`` field; each unique image is kept
once, named by the SHA-256 of its stored bytes. Needs pyarrow (``--group m2a``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PINS = {
    "BLINK": ("BLINK-Benchmark/BLINK", "a3666eb249237ba3d5eca8db21176cc47967e040", "BLINK"),
    "MMMU-Pro": ("MMMU/MMMU_Pro", "0d7426df4ccb3d8704a992fe6850abee7c262127", "MMMU_Pro"),
}
"""Benchmark -> (HF dataset repo, revision, local folder name)."""


def image_bytes(parquet: Path):
    """Every non-empty image cell of every image column."""

    import pyarrow.parquet as pq

    table = pq.read_table(parquet)
    for name in table.column_names:
        if not str(table.schema.field(name).type).startswith("struct<bytes"):
            continue
        for cell in table.column(name).to_pylist():
            if cell and cell.get("bytes"):
                yield cell["bytes"]


def extract(source: Path, out: Path) -> list[str]:
    """Write each unique image under ``out`` as ``<sha256>``; return the sorted hashes."""

    out.mkdir(parents=True, exist_ok=True)
    hashes: set[str] = set()
    for parquet in sorted(Path(source).rglob("*.parquet")):
        for data in image_bytes(parquet):
            digest = hashlib.sha256(data).hexdigest()
            if digest not in hashes:
                (out / digest).write_bytes(data)
                hashes.add(digest)
    return sorted(hashes)
