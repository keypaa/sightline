from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sightline.m2a.manifest import manifest, splits, usable_records

TOKENS_PER_CONVERSATION = 3179


def clean_decontamination(root: Path, hits: list[dict] | None = None) -> None:
    hits = hits or []
    (root / "decontamination.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hits))
    (root / "decontamination_report.json").write_text(json.dumps({"n_contaminated": len(hits)}))


def records(n: int) -> list[dict]:
    return [
        {"id": i, "source": "coco", "hash": i * 7, "license_name": "CC BY 4.0"} for i in range(n)
    ]


def test_splits_are_disjoint_and_complete() -> None:
    parts = splits(records(300), seed=0)
    flat = [r["id"] for part in parts.values() for r in part]

    assert set(parts) == {"train", "val", "test"}
    assert len(flat) == 300
    assert len(set(flat)) == 300


def test_split_assignment_is_reproducible() -> None:
    assert splits(records(300), seed=0) == splits(records(300), seed=0)


def test_a_different_seed_changes_the_assignment() -> None:
    assert splits(records(300), seed=0) != splits(records(300), seed=1)


def test_split_sizes_follow_the_documented_ratio() -> None:
    parts = splits(records(3000), seed=0)

    assert abs(len(parts["train"]) - 2400) <= 2
    assert abs(len(parts["val"]) - 300) <= 2
    assert abs(len(parts["test"]) - 300) <= 2


def test_manifest_records_the_hash_and_the_budget(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    rows = [
        {"id": r["id"], "source": r["source"], "license_name": r["license_name"]}
        for r in records(40)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    result = manifest(path)

    assert result["n_conversations"] == 40
    assert result["input_sha256"] == _sha256(path)
    assert result["tokens_projected"] == 40 * 3179
    assert result["licences"] == {"CC BY 4.0": 40}
    assert result["sources"] == {"coco": 40}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_manifest_does_not_count_unparsed_rows(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    rows = [
        {"id": 0, "source": "coco", "license_name": "CC BY 4.0", "parsed": True},
        {"id": 1, "source": "coco", "license_name": "CC BY 4.0", "parsed": False},
        {"id": 2, "source": "coco", "license_name": "CC BY 4.0", "parsed": True},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    result = manifest(path)

    assert result["n_conversations"] == 2
    assert result["tokens_projected"] == 2 * TOKENS_PER_CONVERSATION


def test_usable_records_drops_only_explicit_failure() -> None:
    rows = [{"id": 0}, {"id": 1, "parsed": True}, {"id": 2, "parsed": False}]

    assert [r["id"] for r in usable_records(rows)] == [0, 1]


def test_manifest_reports_sources_and_collisions(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    rows = [
        {
            "id": 0,
            "source": "coco",
            "license_name": "CC BY 2.0",
            "parsed": True,
            "model": "Qwen/Qwen3.6-27B-FP8",
            "sha256": "aa",
        },
        {
            "id": 1,
            "source": "coco",
            "license_name": "CC BY 2.0",
            "parsed": True,
            "model": "Qwen/Qwen3.6-27B-FP8",
            "sha256": "bb",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    result = manifest(path)
    assert result["source_count"] == 1
    assert result["sources"] == {"coco": 2}
    assert result["annotators"] == {"Qwen/Qwen3.6-27B-FP8": 2}
    assert result["n_cross_split_hash_collisions"] == 0


def test_manifest_records_order_seed_and_category_coverage(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    rows = [
        {"id": 0, "parsed": True, "order_seed": 7, "category": "counting", "sha256": "aa"},
        {"id": 1, "parsed": True, "order_seed": 7, "category": "counting", "sha256": "bb"},
        {"id": 2, "parsed": True, "order_seed": 7, "category": "spatial", "sha256": "cc"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    result = manifest(path)

    assert result["order_seed"] == 7
    assert result["category_coverage"] == {"counting": 2, "spatial": 1}


def test_manifest_omits_category_coverage_when_unrecorded(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    path.write_text(json.dumps({"id": 0, "source": "coco", "parsed": True}) + "\n")

    result = manifest(path)

    assert "category_coverage" not in result
    assert result["order_seed"] is None


def test_manifest_counts_colliding_ids_not_duplicate_pairs(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    rows = [{"id": i, "parsed": True, "sha256": "shared"} for i in range(10)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    result = manifest(path)

    assert result["n_cross_split_hash_collisions"] == 10


def test_manifest_collision_count_follows_explicit_seed_not_order_seed(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    rows = [
        {
            "id": i,
            "parsed": True,
            "order_seed": 7,
            "sha256": "shared" if i in (0, 2) else f"h{i}",
        }
        for i in range(20)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    # ids 0 and 2 share a hash: seed 0 puts both in train, seed 1 splits them.
    parts = splits(usable_records(rows), seed=1)
    locations = {row["id"]: name for name, part in parts.items() for row in part}
    assert {locations[0], locations[2]} == {"train", "val"}

    assert manifest(path)["n_cross_split_hash_collisions"] == 0
    assert manifest(path, seed=1)["n_cross_split_hash_collisions"] == 2
    assert manifest(path, seed=1)["order_seed"] == 7


def test_cmd_manifest_collision_count_matches_written_splits(tmp_path: Path) -> None:
    import argparse

    from tools import build_m2a

    root = tmp_path / "run"
    root.mkdir()
    rows = [
        {
            "id": i,
            "parsed": True,
            "order_seed": 7,
            "sha256": "shared" if i in (0, 2) else f"h{i}",
        }
        for i in range(20)
    ]
    (root / "conversations.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    clean_decontamination(root)

    build_m2a.cmd_manifest(argparse.Namespace(root=root, seed=1))

    result = json.loads((root / "manifest.json").read_text())
    written = {
        row["id"]
        for name in ("train", "val", "test")
        for row in build_m2a.read_jsonl(root / f"split_{name}.jsonl")
    }
    assert written == set(range(20))
    assert result["n_cross_split_hash_collisions"] == 2
    assert result["order_seed"] == 7


def _manifest_run(tmp_path: Path, hits: list[dict] | None, *, decontaminated: bool = True):
    import argparse

    from tools import build_m2a

    root = tmp_path / "run"
    root.mkdir()
    rows = [{"id": i, "parsed": True, "sha256": f"h{i}"} for i in range(20)]
    (root / "conversations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if decontaminated:
        clean_decontamination(root, hits)
    build_m2a.cmd_manifest(argparse.Namespace(root=root, seed=0))
    written = {
        row["id"]
        for name in ("train", "val", "test")
        for row in build_m2a.read_jsonl(root / f"split_{name}.jsonl")
    }
    return written, json.loads((root / "manifest.json").read_text())


def test_a_contaminated_image_enters_no_split(tmp_path: Path) -> None:
    """decontamination.jsonl was written but never read, so flagged images were trained on."""

    hits = [
        {"id": 3, "benchmark": "BLINK", "sha256": "h3", "similarity": 1.0},
        {"id": 3, "benchmark": "MMMU-Pro", "sha256": "h3", "similarity": 0.97},
        {"id": 11, "benchmark": "BLINK", "sha256": "h11", "similarity": 1.0},
    ]
    written, result = _manifest_run(tmp_path, hits)
    assert written == set(range(20)) - {3, 11}
    assert result["excluded_contaminated"] == 2


def test_the_manifest_stage_needs_a_decontamination_report(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(FileNotFoundError, match="decontaminate"):
        _manifest_run(tmp_path, None, decontaminated=False)
