from __future__ import annotations

import json
from pathlib import Path

from sightline.config import load_config
from sightline.record import RunRecord, git_state, library_versions

SHIPPED = Path(__file__).resolve().parents[2] / "configs" / "m1_qwen3_k3.json"


def test_run_record_has_required_sections(tmp_path: Path) -> None:
    rec = RunRecord(root=tmp_path, dry_run=True)
    path = rec.write()
    data = json.loads(Path(path).read_text())
    for key in (
        "schema_version",
        "run_id",
        "created_utc",
        "dry_run",
        "code",
        "config",
        "runtime",
        "models",
        "chat_template",
        "seed",
        "environment",
        "attention_backend",
        "dtypes",
        "metrics_path",
        "gpu_hours",
        "outcome",
    ):
        assert key in data, key
    assert data["dry_run"] is True
    assert data["code"]["commit"]
    assert data["seed"] == 0
    assert data["attention_backend"] == "sdpa"
    assert data["tower_attention_backend"] == "eager"


def test_metrics_jsonl_roundtrip(tmp_path: Path) -> None:
    rec = RunRecord(root=tmp_path, dry_run=True)
    rec.write()
    rec.append_metric({"step": 0, "loss": 1.0})
    rec.append_metric({"step": 1, "loss": 0.5})
    lines = rec.metrics_path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["step"] == 0
    assert json.loads(lines[1])["loss"] == 0.5


def test_runtime_and_config_are_recorded(tmp_path: Path) -> None:
    cfg = load_config(SHIPPED, ["training.seed=2", "training.lr=1e-4"])
    rec = RunRecord(
        root=tmp_path,
        config=cfg,
        runtime={"reader_hidden_size": 2048, "reader_attn": "flash_attention_2"},
    )
    data = json.loads(rec.write().read_text())
    assert data["config"] == cfg.to_dict()
    assert data["seed"] == 2
    assert data["runtime"]["reader_hidden_size"] == 2048
    assert data["attention_backend"] == "flash_attention_2"
    assert data["chat_template"]["enable_thinking"] is False
    assert data["chat_template"]["rendered_sha256"].startswith("1d91a8fe")


def test_outcome_override(tmp_path: Path) -> None:
    rec = RunRecord(root=tmp_path, dry_run=False, outcome="done")
    assert json.loads(rec.write().read_text())["outcome"] == "done"


def test_gpu_hours_override(tmp_path: Path) -> None:
    rec = RunRecord(root=tmp_path, dry_run=False, gpu_hours=1.5)
    assert json.loads(rec.write().read_text())["gpu_hours"] == 1.5


def test_git_state_has_commit_branch_and_dirty() -> None:
    root = Path(__file__).resolve().parents[2]
    state = git_state(root)
    assert len(state["commit"]) == 40
    assert state["branch"]
    assert isinstance(state["dirty"], bool)


def test_library_versions_has_core_packages() -> None:
    versions = library_versions()
    assert versions["python"]
    assert versions["torch"]
    assert versions["transformers"]


def test_rewrite_keeps_created_utc_and_updates_gpu_hours(tmp_path: Path) -> None:
    """A record written at the start and rewritten at the end keeps its start time."""

    rec = RunRecord(root=tmp_path, dry_run=False)
    first = json.loads(rec.write().read_text())
    rec.gpu_hours = 0.25
    rec.outcome = "finished"
    second = json.loads(rec.write().read_text())
    assert second["created_utc"] == first["created_utc"]
    assert second["gpu_hours"] == 0.25
    assert second["outcome"] == "finished"
