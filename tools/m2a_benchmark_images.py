"""Extract every BLINK and MMMU-Pro image from the pinned parquet files (DECISIONS/0070).

Each unique image is written once as ``<out>/<benchmark>/<sha256>`` (the hash of its
stored bytes), and ``--manifest`` lists the hashes per benchmark, in the format
``sightline.m2a.decontaminate.load_benchmark_hashes`` reads. Needs ``uv sync --group m2a``.

    PYTHONPATH=src uv run --group m2a python tools/m2a_benchmark_images.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sightline.m2a.benchmarks import PINS, extract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/benchmarks"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/benchmarks/images"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("docs/manifests/m2a_benchmark_images.json")
    )
    args = parser.parse_args()
    manifest = {
        name: extract(args.root / folder, args.out / name) for name, (_, _, folder) in PINS.items()
    }
    args.manifest.write_text(json.dumps(manifest, indent=0) + "\n")
    print(json.dumps({name: len(hashes) for name, hashes in manifest.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
