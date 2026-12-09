"""Decontaminate the M2a corpus against BLINK and MMMU-Pro: exact hashes, then SSCD.

Writes ``decontamination.jsonl`` (one row per hit) and ``decontamination_report.json``
under ``--root``; ``build_m2a.py manifest`` excludes every flagged image (0063). The
corpus files are never edited (0047). This local path embeds on the CPU and caches
under ``--embeddings``; the real run uses ``modal/sscd_decontaminate.py``, which embeds
on a GPU and keeps the embeddings in the HF bucket (DECISIONS/0070).

    PYTHONPATH=src uv run python tools/m2a_decontaminate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from sightline.io import file_sha256, read_jsonl
from sightline.m2a.decontaminate import (
    REQUIRED_BENCHMARKS,
    SSCD_THRESHOLD,
    find_contamination,
    load_benchmark_hashes,
    similarity_rows,
    write_report,
)
from sightline.m2a.manifest import usable_records
from sightline.m2a.sscd import SscdEmbedder, best_matches

SSCD_MODEL = Path("artifacts/benchmarks/sscd_disc_mixup.torchscript.pt")
SSCD_SHA256 = "9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56"


def corpus_records(root: Path, images_dir: Path) -> list[dict]:
    rows = usable_records(read_jsonl(root / "conversations.jsonl"))
    return [{"id": r["id"], "sha256": r["sha256"], "path": images_dir / r["file_name"]}
            for r in rows]  # fmt: skip


def cached_embeddings(embed, paths: list[Path], cache: Path) -> torch.Tensor:
    """Embed ``paths`` once; a cache for another list of paths is not reused."""

    key = [str(p) for p in paths]
    if cache.exists():
        saved = torch.load(cache)
        if saved["paths"] == key:
            return saved["embeddings"]
    embeddings = embed(paths)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"paths": key, "embeddings": embeddings}, cache)
    return embeddings


def sscd_scores(corpus: torch.Tensor, references: dict[str, tuple[list[str], torch.Tensor]]):
    """Each corpus image's best (cosine, benchmark hash) per benchmark, and their spread."""

    best, nearest = {}, {}
    for name, (hashes, refs) in sorted(references.items()):
        scores, index = best_matches(corpus, refs)
        best[name] = [(float(s), hashes[i]) for s, i in zip(scores, index, strict=True)]
        nearest[name] = describe(scores)
    return best, nearest


def write_outputs(args, records, benchmark, best, nearest) -> dict:
    """The hit rows and the report under ``args.root``; the corpus files are not touched."""

    exact = find_contamination(records, benchmark)
    rows = exact + similarity_rows(records, best, exact, args.threshold)
    summary = write_report(
        args.root / "decontamination.jsonl",
        rows,
        len(records),
        checked_benchmarks=sorted(benchmark),
    )
    summary.update(
        n_exact=len(exact),
        sscd_threshold=args.threshold,
        sscd_model_sha256=args.sscd_sha256,
        benchmark_manifest_sha256=file_sha256(args.benchmark_manifest),
        n_benchmark_images={name: len(hashes) for name, hashes in benchmark.items()},
        best_score=nearest,
    )
    (args.root / "decontamination_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def required_benchmarks(path: Path) -> dict[str, set[str]]:
    benchmark = load_benchmark_hashes(path)
    missing = [name for name in REQUIRED_BENCHMARKS if name not in benchmark]
    if missing:
        raise ValueError(f"benchmark manifest is missing required benchmarks: {missing}")
    return benchmark


def run(args: argparse.Namespace, embed) -> dict:
    """Local run: embed with ``embed`` (cached under ``args.embeddings``), then report."""

    benchmark = required_benchmarks(args.benchmark_manifest)
    records = corpus_records(args.root, args.images_dir)
    corpus = cached_embeddings(embed, [r["path"] for r in records], args.embeddings / "corpus.pt")
    references = {}
    for name in sorted(benchmark):
        hashes = sorted(benchmark[name])
        paths = [args.benchmark_images / name / sha for sha in hashes]
        references[name] = (hashes, cached_embeddings(embed, paths, args.embeddings / f"{name}.pt"))
    best, nearest = sscd_scores(corpus, references)
    return write_outputs(args, records, benchmark, best, nearest)


def describe(scores: torch.Tensor) -> dict:
    """Where the corpus's best matches fall, so a clean result can be read, not assumed."""

    q = (
        torch.quantile(scores.float(), torch.tensor([0.5, 0.99, 0.999])).tolist()
        if len(scores)
        else []
    )
    return {
        "max": round(float(scores.max()), 4) if len(scores) else None,
        "p50_p99_p999": [round(v, 4) for v in q],
        "n_at_least_0.80": int((scores >= 0.80).sum()),
        "n_at_least_0.90": int((scores >= 0.90).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/m2a_iter20k"))
    parser.add_argument("--images-dir", type=Path, default=Path("artifacts/m2a_images"))
    parser.add_argument(
        "--benchmark-manifest", type=Path, default=Path("docs/manifests/m2a_benchmark_images.json")
    )
    parser.add_argument(
        "--benchmark-images", type=Path, default=Path("artifacts/benchmarks/images")
    )
    parser.add_argument("--embeddings", type=Path, default=Path("artifacts/benchmarks/sscd"))
    parser.add_argument("--sscd-model", type=Path, default=SSCD_MODEL)
    parser.add_argument("--sscd-sha256", default=SSCD_SHA256)
    parser.add_argument("--threshold", type=float, default=SSCD_THRESHOLD)
    args = parser.parse_args()
    embedder = SscdEmbedder.load(args.sscd_model, args.sscd_sha256)
    print(json.dumps(run(args, embedder.embed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
