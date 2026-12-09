"""Decontaminate the M2a image corpus against MMMU-Pro and BLINK.

FineVision's 66-benchmark dedup covers neither benchmark [V — DECISIONS 0046],
so a COCO-only corpus carries no decontamination claim until it is checked here.
This module reports contaminated rows; it never deletes or edits corpus files.

Benchmark manifest format
-------------------------
A JSON object mapping benchmark name to a list of image sha256 values::

    {"MMMU-Pro": ["<sha256>", ...], "BLINK": ["<sha256>", ...]}

or a JSONL file with one such object per line (objects are merged). Only hashes
are stored here; ``tools/m2a_benchmark_images.py`` writes the images and the
manifest from the pinned parquet files (DECISIONS/0070).

Detection has two layers:

- **Exact:** sha256 membership. It needs no image files and no model, and its rows
  report ``similarity: 1.0`` (``find_contamination``).
- **Similarity:** each image's best SSCD cosine against each benchmark, computed
  once per image by ``sightline.m2a.sscd`` (vectorised, DECISIONS/0070, replacing
  0047's pairwise callable); a score at or above ``SSCD_THRESHOLD`` is a hit
  (``similarity_rows``). ``tools/m2a_decontaminate.py`` runs both.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SSCD_THRESHOLD = 0.75
"""SSCD cosine at or above which an image is a copy (DECISIONS/0072, superseding 0046's
0.95: every BLINK pair from 0.805 to 0.945 was the same photo, and no score fell
between 0.60 and 0.80)."""

REQUIRED_BENCHMARKS = ("MMMU-Pro", "BLINK")
"""Both benchmarks must be present; a missing one is a failure, not a clean run."""


def load_benchmark_hashes(path: Path) -> dict[str, set[str]]:
    """Read a benchmark manifest as ``{name: {sha256, ...}}``.

    JSON and JSONL are both accepted so a manifest can be assembled incrementally
    one benchmark at a time without rewriting a single large object.
    """

    text = Path(path).read_text(encoding="utf-8")
    stripped = text.strip()
    try:
        objects = [json.loads(stripped)]
    except json.JSONDecodeError:
        objects = [json.loads(line) for line in text.splitlines() if line.strip()]

    result: dict[str, set[str]] = {}
    for obj in objects:
        for name, hashes in obj.items():
            result.setdefault(name, set()).update(hashes)
    return result


def find_contamination(
    records: list[dict[str, Any]], benchmark: Mapping[str, set[str]]
) -> list[dict[str, Any]]:
    """Exact layer: one row per (record, benchmark) whose image bytes are a benchmark's."""

    return [
        {"id": record["id"], "benchmark": name, "sha256": record["sha256"], "similarity": 1.0}
        for record in records
        for name in sorted(benchmark)
        if record["sha256"] in benchmark[name]
    ]


def similarity_rows(
    records: list[dict[str, Any]],
    best: Mapping[str, Sequence[tuple[float, str]]],
    exact: list[dict[str, Any]],
    threshold: float = SSCD_THRESHOLD,
) -> list[dict[str, Any]]:
    """SSCD layer: rows for records whose best match reaches ``threshold``.

    ``best[name][i]`` is record ``i``'s highest SSCD cosine against benchmark ``name``
    and the hash of that benchmark image. A (record, benchmark) pair the exact layer
    already reported is not reported twice.
    """

    seen = {(row["id"], row["benchmark"]) for row in exact}
    return [
        {"id": record["id"], "benchmark": name, "sha256": record["sha256"],
         "similarity": round(score, 6), "match": match}
        for name in sorted(best)
        for record, (score, match) in zip(records, best[name], strict=True)
        if score >= threshold and (record["id"], name) not in seen
    ]  # fmt: skip


def write_report(
    path: Path,
    rows: list[dict[str, Any]],
    n_records: int,
    *,
    checked_benchmarks: list[str] | None = None,
) -> dict[str, Any]:
    """Write the hit rows as JSONL and return the run summary.

    ``checked_benchmarks`` makes the report auditable: passing the names that
    were checked keeps a zero-count benchmark visible, so a clean run proves both
    benchmarks were examined rather than one being silently skipped. Without it,
    the counts describe only the rows actually found.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    counts = Counter(row["benchmark"] for row in rows)
    if checked_benchmarks is None:
        per_benchmark = dict(counts)
    else:
        per_benchmark = {name: counts.get(name, 0) for name in checked_benchmarks}
    return {
        "n_records": n_records,
        "n_contaminated": len(rows),
        "per_benchmark": per_benchmark,
    }


def contaminated_ids(root: Path) -> set[Any]:
    """Ids the decontaminate stage flagged, for the manifest stage to exclude.

    The report must exist: a corpus that was never checked has no decontamination
    claim, so splitting it would silently skip DECISIONS/0046 measurement #1.
    """

    if not (Path(root) / "decontamination_report.json").exists():
        raise FileNotFoundError(
            f"{root}/decontamination_report.json is missing: run the decontaminate stage first"
        )
    hits = Path(root) / "decontamination.jsonl"
    lines = hits.read_text().splitlines() if hits.exists() else []
    return {json.loads(line)["id"] for line in lines if line.strip()}
