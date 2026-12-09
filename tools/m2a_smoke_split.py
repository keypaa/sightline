"""Write a small M2a training split for the Phase 7 smoke and overfit runs (DECISIONS/0071).

The first N parsed conversations of the 20k corpus, in file order, with their images,
under one directory that Modal uploads. It is plumbing data: it predates the 0049 gate
and the manifest split, and nothing trained on it is evidence for G2.

    PYTHONPATH=src python tools/m2a_smoke_split.py --n 32
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from sightline.io import read_jsonl
from sightline.m2a.manifest import usable_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conversations", type=Path, default=Path("experiments/m2a_iter20k/conversations.jsonl")
    )
    parser.add_argument("--images-dir", type=Path, default=Path("artifacts/m2a_images"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/m2a_smoke"))
    parser.add_argument("--n", type=int, default=32)
    args = parser.parse_args()

    rows = usable_records(read_jsonl(args.conversations))[: args.n]
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    for row in rows:
        shutil.copy2(args.images_dir / row["file_name"], args.out / "images" / row["file_name"])
    lines = "".join(json.dumps(row) + "\n" for row in rows)
    (args.out / "split_train.jsonl").write_text(lines)
    print(f"wrote {len(rows)} conversations to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
