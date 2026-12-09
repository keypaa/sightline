"""Tests for SSCD decontamination against MMMU-Pro and BLINK.

The SSCD model is never loaded here: embeddings come from a stub (DECISIONS/0070).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from sightline.m2a.decontaminate import (
    REQUIRED_BENCHMARKS,
    SSCD_THRESHOLD,
    find_contamination,
    load_benchmark_hashes,
    similarity_rows,
    write_report,
)


def test_exact_hash_match_is_contamination():
    records = [{"id": 0, "sha256": "aa", "path": "/x/0.jpg"}]
    hits = find_contamination(records, {"MMMU-Pro": {"aa"}})
    assert hits == [{"id": 0, "benchmark": "MMMU-Pro", "sha256": "aa", "similarity": 1.0}]


def test_report_counts_per_benchmark(tmp_path: Path) -> None:
    rows = [
        {"id": 0, "benchmark": "MMMU-Pro", "sha256": "aa", "similarity": 1.0},
        {"id": 1, "benchmark": "BLINK", "sha256": "bb", "similarity": 1.0},
    ]
    summary = write_report(tmp_path / "r.jsonl", rows, n_records=10)
    assert summary["n_contaminated"] == 2
    assert summary["per_benchmark"] == {"MMMU-Pro": 1, "BLINK": 1}


def test_report_names_both_benchmarks_even_when_clean(tmp_path: Path) -> None:
    summary = write_report(tmp_path / "r.jsonl", [], n_records=5)
    assert summary["per_benchmark"] == {}
    assert summary["n_contaminated"] == 0


def test_report_names_every_checked_benchmark_even_when_clean(tmp_path: Path) -> None:
    """A zero count must still show that both benchmarks were checked."""

    summary = write_report(
        tmp_path / "r.jsonl",
        [],
        n_records=5,
        checked_benchmarks=list(REQUIRED_BENCHMARKS),
    )
    assert summary["per_benchmark"] == {"MMMU-Pro": 0, "BLINK": 0}
    assert summary["n_contaminated"] == 0


def test_write_report_writes_the_rows_as_jsonl(tmp_path: Path) -> None:
    rows = [{"id": 0, "benchmark": "BLINK", "sha256": "bb", "similarity": 0.97}]
    write_report(tmp_path / "r.jsonl", rows, n_records=3)
    written = [json.loads(line) for line in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert written == rows


def test_load_benchmark_hashes_reads_json(tmp_path: Path) -> None:
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"MMMU-Pro": ["aa", "bb"], "BLINK": ["cc"]}))
    assert load_benchmark_hashes(path) == {
        "MMMU-Pro": {"aa", "bb"},
        "BLINK": {"cc"},
    }


def test_load_benchmark_hashes_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "b.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"MMMU-Pro": ["aa"]}),
                json.dumps({"BLINK": ["bb", "cc"]}),
            ]
        )
        + "\n"
    )
    assert load_benchmark_hashes(path) == {
        "MMMU-Pro": {"aa"},
        "BLINK": {"bb", "cc"},
    }


def test_similarity_rows_flag_scores_at_the_threshold_and_skip_exact_pairs() -> None:
    records = [{"id": 0, "sha256": "aa"}, {"id": 1, "sha256": "bb"}, {"id": 2, "sha256": "cc"}]
    best = {"BLINK": [(0.99, "x"), (SSCD_THRESHOLD, "y"), (SSCD_THRESHOLD - 0.01, "z")]}
    exact = [{"id": 0, "benchmark": "BLINK", "sha256": "aa", "similarity": 1.0}]
    rows = similarity_rows(records, best, exact)
    assert rows == [
        {"id": 1, "benchmark": "BLINK", "sha256": "bb", "similarity": SSCD_THRESHOLD,
         "match": "y"}
    ]  # fmt: skip


def _corpus(tmp_path: Path, shas: list[str]) -> argparse.Namespace:
    root, images, bench = tmp_path / "run", tmp_path / "images", tmp_path / "bench"
    root.mkdir()
    rows = [
        {"id": i, "sha256": sha, "file_name": f"{i}.jpg", "parsed": True, "messages": []}
        for i, sha in enumerate(shas)
    ]
    (root / "conversations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = tmp_path / "benchmarks.json"
    manifest.write_text(json.dumps({"MMMU-Pro": ["mm"], "BLINK": ["aa"]}))
    return argparse.Namespace(
        root=root,
        images_dir=images,
        benchmark_manifest=manifest,
        benchmark_images=bench,
        embeddings=tmp_path / "emb",
        threshold=SSCD_THRESHOLD,
        sscd_sha256="stub",
    )


def stub_embed(near: set[str]):
    """Corpus images in ``near`` and the MMMU-Pro image share a descriptor; every other
    image gets its own direction, so its best cosine is 0."""

    axes: dict[str, int] = {}

    def embed(paths):
        rows = torch.zeros(len(paths), 16)
        for i, path in enumerate(paths):
            name = path.name if path.name not in near and path.name != "mm" else "shared"
            rows[i, axes.setdefault(name, len(axes))] = 1.0
        return rows

    return embed


def test_run_reports_exact_and_sscd_hits_without_touching_the_corpus(tmp_path: Path) -> None:
    from tools import m2a_decontaminate

    args = _corpus(tmp_path, ["aa", "bb", "cc"])
    before = (args.root / "conversations.jsonl").read_text()
    summary = m2a_decontaminate.run(args, stub_embed({"1.jpg"}))
    hits = [
        json.loads(line) for line in (args.root / "decontamination.jsonl").read_text().splitlines()
    ]
    assert {(h["id"], h["benchmark"]) for h in hits} == {(0, "BLINK"), (1, "MMMU-Pro")}
    assert summary["n_exact"] == 1
    assert summary["per_benchmark"] == {"BLINK": 1, "MMMU-Pro": 1}
    assert json.loads((args.root / "decontamination_report.json").read_text()) == summary
    assert (args.root / "conversations.jsonl").read_text() == before


def test_run_names_both_benchmarks_when_clean(tmp_path: Path) -> None:
    from tools import m2a_decontaminate

    args = _corpus(tmp_path, ["bb"])
    summary = m2a_decontaminate.run(args, stub_embed(set()))
    assert summary["n_contaminated"] == 0
    assert summary["per_benchmark"] == {"BLINK": 0, "MMMU-Pro": 0}


def test_run_refuses_a_manifest_missing_a_benchmark(tmp_path: Path) -> None:
    from tools import m2a_decontaminate

    args = _corpus(tmp_path, ["bb"])
    args.benchmark_manifest.write_text(json.dumps({"MMMU-Pro": ["mm"]}))
    with pytest.raises(ValueError, match="BLINK"):
        m2a_decontaminate.run(args, stub_embed(set()))


def test_embeddings_are_cached_and_reused(tmp_path: Path) -> None:
    from tools import m2a_decontaminate

    args = _corpus(tmp_path, ["bb", "cc"])
    m2a_decontaminate.run(args, stub_embed(set()))

    def refuse(paths):
        raise AssertionError("re-embedded")

    m2a_decontaminate.run(args, refuse)
