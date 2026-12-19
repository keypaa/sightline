"""Stage the replication's caption data on the box (DECISIONS/0096).

Downloads ``lmms-lab/COCO-Caption``'s 13 val shards at the pinned revision and writes
each row's image bytes, as stored, to ``<out>/images/<row>.jpg``, plus ``index.jsonl``
(row, COCO id, file name, the 5 captions, SHA-256). Rows keep the order the snapshot's
``load_dataset(..., split="val")`` gives: shards sorted by name, rows in file order.
Also fetches the snapshot's 5 Flickr30k demo images: the first 5 distinct ``img_id``
rows of ``lmms-lab/flickr30k`` test, re-saved as JPEG quality 95, as it did.

  PYTHONPATH=src python tools/build_coco_captions.py --out artifacts/coco_captions
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image

COCO = ("lmms-lab/COCO-Caption", "c3213b54e173ae86517d481de17f31439d6f8c72")
FLICKR = ("lmms-lab/flickr30k", "765d117f3eec816f2bfdc2d73ebb50a6f77b86a4")
N_DEMO = 5


def shards(repo: str, revision: str, prefix: str) -> list[str]:
    names = list_repo_files(repo, repo_type="dataset", revision=revision)
    return sorted(n for n in names if n.startswith(f"data/{prefix}-") and n.endswith(".parquet"))


def fetch(repo: str, revision: str, name: str) -> str:
    return hf_hub_download(repo, name, repo_type="dataset", revision=revision)


def write_rows(path: str, images: Path, index, start: int) -> int:
    table = pq.read_table(path, columns=["image", "answer", "id", "file_name"])
    for offset, row in enumerate(table.to_pylist()):
        data = row["image"]["bytes"]
        number = start + offset
        (images / f"{number:05d}.jpg").write_bytes(data)
        record = {
            "row": number,
            "id": row["id"],
            "file_name": row["file_name"],
            "captions": row["answer"],
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        index.write(json.dumps(record) + "\n")
    return start + table.num_rows


def build_coco(out: Path) -> int:
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = 0
    with open(out / "index.jsonl.tmp", "w") as index:
        for name in shards(*COCO, "val"):
            rows = write_rows(fetch(*COCO, name), images, index, rows)
            print(f"{name}: {rows} rows", flush=True)
    (out / "index.jsonl.tmp").replace(out / "index.jsonl")
    return rows


def build_demo(out: Path) -> list[dict]:
    demo = out / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    first = fetch(*FLICKR, shards(*FLICKR, "test")[0])
    seen, meta = set(), []
    for row in pq.read_table(first, columns=["image", "caption", "img_id"]).to_pylist():
        if row["img_id"] in seen or len(meta) == N_DEMO:
            continue
        seen.add(row["img_id"])
        path = demo / f"flickr_{len(meta)}.jpg"
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(path, quality=95)
        meta.append({"path": str(path), "img_id": row["img_id"], "ref_caption": row["caption"]})
    (demo / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="artifacts/coco_captions")
    args = parser.parse_args()
    out = Path(args.out)
    if not (out / "index.jsonl").exists():
        print(f"COCO val rows: {build_coco(out)}", flush=True)
    demo = build_demo(out)
    pins = {"coco": "@".join(COCO), "flickr": "@".join(FLICKR), "demo": len(demo)}
    (out / "pins.json").write_text(json.dumps(pins, indent=1))
    print(json.dumps(pins), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
