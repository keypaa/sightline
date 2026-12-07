from __future__ import annotations

from pathlib import Path

from sightline.io import write_jsonl
from tools import g0_report


def g1_event(blank: float = 0.0) -> dict:
    controls = {"blank": blank, "mismatched": 0.0, "no_tokens": 0.0}
    report = {"color": {"correct": 1.0, "chance": 0.125, "controls": controls, "untrained": 0.0}}
    return {"event": "g1", "eval_split": "test", "parser": "exact", "report": report}


def acc(step: int, value: float) -> dict:
    return {"event": "m1b_acc", "step": step, "accuracy": {"color": value}}


def write_seed(root: Path, seed: int, rows: list[dict]) -> None:
    write_jsonl(root / f"seed{seed}" / "metrics.jsonl", rows)


def test_steps_to_target_is_the_first_step_at_99_percent() -> None:
    events = [acc(25, 0.5), acc(50, 0.99), acc(75, 0.9), acc(100, 1.0)]
    assert g0_report.steps_to_target(events) == 50
    assert g0_report.steps_to_target([acc(25, 0.98)]) is None


def test_all_seeds_passing_passes(tmp_path: Path) -> None:
    for seed in (0, 1, 2):
        write_seed(tmp_path, seed, [acc(25, 0.5), acc(100, 1.0), g1_event()])
    verdicts = [g0_report.seed_verdict(tmp_path, s) for s in (0, 1, 2)]
    assert all(v["pass"] for v in verdicts)
    assert verdicts[0]["steps_to_99"] == 100
    assert "**G0: PASS**" in g0_report.render(verdicts, tmp_path)


def test_a_control_above_chance_fails(tmp_path: Path) -> None:
    write_seed(tmp_path, 0, [acc(25, 1.0), g1_event(blank=0.25)])
    assert not g0_report.seed_verdict(tmp_path, 0)["pass"]


def test_never_reaching_99_percent_fails(tmp_path: Path) -> None:
    write_seed(tmp_path, 0, [acc(500, 0.97), g1_event()])
    verdict = g0_report.seed_verdict(tmp_path, 0)
    assert verdict["steps_to_99"] is None
    assert not verdict["pass"]


def test_a_missing_seed_fails_and_is_reported(tmp_path: Path) -> None:
    verdict = g0_report.seed_verdict(tmp_path, 1)
    assert verdict == {"seed": 1, "status": "missing", "pass": False}
    assert "| 1 | missing |" in g0_report.render([verdict], tmp_path)
