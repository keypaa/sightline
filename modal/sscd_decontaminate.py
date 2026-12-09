"""SSCD decontamination of the M2a corpus on a Modal GPU (DECISIONS/0070).

The container fetches everything itself, so nothing large is uploaded from here:
- the COCO images, from the URLs the corpus records, each checked against its SHA-256;
- BLINK and MMMU-Pro, from their pinned HF revisions, with the extracted image hashes
  checked against ``docs/manifests/m2a_benchmark_images.json``;
- the SSCD model, checked against its pinned SHA-256.

It embeds every image on the GPU and writes the embeddings straight to the HF bucket
(Modal secret ``huggingface-token``), so they never land on this machine. Only the
best-match scores come back; the hit rows and the report are then written locally by
``tools/m2a_decontaminate.write_outputs``, exactly as a local run writes them.

    python3 modal/sscd_decontaminate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "hf://buckets/keypa/sightline-runs/sscd/m2a_iter20k"
SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
PACKAGES = [
    "torch==2.13.0",
    "numpy==2.5.1",
    "pillow==12.3.0",
    "pyarrow==26.0.1",
    "huggingface-hub==1.25.1",
]

app = modal.App("sightline-sscd")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*PACKAGES, extra_index_url="https://download.pytorch.org/whl/cu130")
    .add_local_dir(ROOT / "src", "/root/src")
    .add_local_dir(ROOT / "tools", "/root/tools")
)


def _get(url: str, attempts: int = 3) -> bytes:
    import urllib.request

    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
    raise RuntimeError("unreachable")


def _fetch_corpus(records: list[dict], out: Path) -> list[Path]:
    """Every corpus image, refused unless its bytes hash to the recorded SHA-256."""

    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    out.mkdir(parents=True, exist_ok=True)

    def one(record: dict) -> Path:
        data = _get(record["url"])
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"{record['url']}: bytes do not match the recorded SHA-256")
        path = out / record["file_name"]
        path.write_bytes(data)
        return path

    with ThreadPoolExecutor(32) as pool:
        return list(pool.map(one, records))


def _benchmarks(manifest: dict[str, list[str]], work: Path) -> dict[str, list[Path]]:
    """Each benchmark's images from its pinned revision, matching the committed manifest."""

    from huggingface_hub import snapshot_download

    from sightline.m2a.benchmarks import PINS, extract

    paths = {}
    for name, (repo, revision, folder) in PINS.items():
        local = work / folder
        snapshot_download(
            repo, repo_type="dataset", revision=revision, allow_patterns="*.parquet",
            local_dir=local,
        )  # fmt: skip
        hashes = extract(local, work / "images" / name)
        if hashes != sorted(manifest[name]):
            raise ValueError(f"{name}: extracted images differ from the committed manifest")
        paths[name] = [work / "images" / name / sha for sha in hashes]
    return paths


def _upload(out: Path, corpus, references, records, sha256: str) -> None:
    import torch
    from huggingface_hub import HfApi

    out.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": [r["id"] for r in records], "sha256": [r["sha256"] for r in records],
                "embeddings": corpus}, out / "corpus.pt")  # fmt: skip
    for name, (hashes, emb) in references.items():
        torch.save({"sha256": hashes, "embeddings": emb}, out / f"{name}.pt")
    meta = {"sscd_model_sha256": sha256, "sscd_url": SSCD_URL, "n_corpus": len(records),
            "n_benchmark": {n: len(h) for n, (h, _) in references.items()}}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    HfApi().sync_bucket(str(out), BUCKET)


@app.function(
    image=image,
    gpu="A10G",
    cpu=8.0,
    memory=32768,
    timeout=4 * 3600,
    secrets=[modal.Secret.from_name("huggingface-token")],
)
def embed_and_score(records: list[dict], manifest: dict[str, list[str]], sha256: str) -> dict:
    import hashlib

    sys.path[:0] = ["/root/src", "/root"]
    from sightline.m2a.sscd import SscdEmbedder
    from tools.m2a_decontaminate import sscd_scores

    work = Path("/tmp/work")
    work.mkdir(parents=True, exist_ok=True)
    model = work / "sscd.pt"
    model.write_bytes(_get(SSCD_URL))
    embedder = SscdEmbedder.load(model, sha256, device="cuda")
    corpus = embedder.embed(_fetch_corpus(records, work / "coco"), workers=8)
    references = {
        name: (sorted(manifest[name]), embedder.embed(paths, workers=8))
        for name, paths in _benchmarks(manifest, work).items()
    }
    _upload(work / "out", corpus, references, records, sha256)
    best, nearest = sscd_scores(corpus, references)
    digest = hashlib.sha256(corpus.numpy().tobytes()).hexdigest()
    return {"best": best, "nearest": nearest, "corpus_embeddings_sha256": digest}


def main() -> int:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from sightline.io import read_jsonl
    from sightline.m2a.manifest import usable_records
    from tools import m2a_decontaminate as tool

    args = argparse.Namespace(
        root=ROOT / "experiments/m2a_iter20k",
        benchmark_manifest=ROOT / "docs/manifests/m2a_benchmark_images.json",
        threshold=tool.SSCD_THRESHOLD,
        sscd_sha256=tool.SSCD_SHA256,
    )
    benchmark = tool.required_benchmarks(args.benchmark_manifest)
    rows = usable_records(read_jsonl(args.root / "conversations.jsonl"))
    records = [{k: r[k] for k in ("id", "sha256", "url", "file_name")} for r in rows]
    manifest = {name: sorted(hashes) for name, hashes in benchmark.items()}
    with app.run():
        result = embed_and_score.remote(records, manifest, args.sscd_sha256)
    best = {name: [tuple(pair) for pair in pairs] for name, pairs in result["best"].items()}
    summary = tool.write_outputs(args, records, benchmark, best, result["nearest"])
    summary["corpus_embeddings_sha256"] = result["corpus_embeddings_sha256"]
    summary["embeddings"] = BUCKET
    (args.root / "decontamination_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
