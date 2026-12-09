"""Extract every BLINK and MMMU-Pro image from the pinned parquet files (DECISIONS/0070).

Each unique image is written once as ``<out>/<benchmark>/<sha256>`` (the hash of its
stored bytes), and ``--manifest`` lists the hashes per benchmark, in the format
``sightline.m2a.decontaminate.load_benchmark_hashes`` reads. Needs ``uv sync --group m2a``.

    PYTHONPATH=src uv run --group m2a python tools/m2a_benchmark_images.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

BENCHMARKS = {"BLINK": "BLINK", "MMMU-Pro": "MMMU_Pro"}


def image_bytes(parquet: Path):
    """Every non-empty image cell of every image column: structs with a ``bytes`` field."""

    import pyarrow.parquet as pq

    table = pq.read_table(parquet)
    for name in table.column_names:
        field = table.schema.field(name)
        if not str(field.type).startswith("struct<bytes"):
            continue
        for cell in table.column(name).to_pylist():
            if cell and cell.get("bytes"):
                yield cell["bytes"]


def extract(source: Path, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    hashes = set()
    for parquet in sorted(source.rglob("*.parquet")):
        for data in image_bytes(parquet):
            digest = hashlib.sha256(data).hexdigest()
            if digest not in hashes:
                (out / digest).write_bytes(data)
                hashes.add(digest)
    return sorted(hashes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/benchmarks"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/benchmarks/images"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("docs/manifests/m2a_benchmark_images.json")
    )
    args = parser.parse_args()
    manifest = {name: extract(args.root / folder, args.out / name)
                for name, folder in BENCHMARKS.items()}  # fmt: skip
    args.manifest.write_text(json.dumps(manifest, indent=0) + "\n")
    print(json.dumps({name: len(hashes) for name, hashes in manifest.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
