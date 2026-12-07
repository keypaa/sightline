#!/usr/bin/env python3
"""Write reports/g0.md from the G0 overfit runs (DECISIONS/0061).

G0 passes when every seed reaches 99% exact match on the 32 training scenes within
500 steps, and its blank, mismatched and no-tokens controls stay at or below
chance. Exact match comes from the ``m1b_acc`` events (every 25 steps); the
controls come from the final ``g1`` event.

    PYTHONPATH=src python tools/g0_report.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sightline.io import read_jsonl
from sightline.report_g1 import load_g1_event

TARGET = 0.99
MAX_STEPS = 500
CONTROLS = ("blank", "mismatched", "no_tokens")


def steps_to_target(events: list[dict]) -> int | None:
    """First logged step at which every task's exact match reaches the target."""

    hits = [
        e["step"]
        for e in events
        if e.get("event") == "m1b_acc" and min(e["accuracy"].values()) >= TARGET
    ]
    return min(hits) if hits else None


def seed_verdict(root: Path, seed: int) -> dict:
    path = root / f"seed{seed}" / "metrics.jsonl"
    events = read_jsonl(path)
    g1 = load_g1_event(path)
    if not events or g1 is None:
        return {"seed": seed, "status": "missing", "pass": False}
    report = g1["report"]["color"]
    steps = steps_to_target(events)
    controls_ok = all(report["controls"][c] <= report["chance"] for c in CONTROLS)
    return {
        "seed": seed,
        "status": "recorded",
        "steps_to_99": steps,
        "correct": report["correct"],
        "chance": report["chance"],
        "controls": {c: report["controls"][c] for c in CONTROLS},
        "untrained": report.get("untrained"),
        "pass": steps is not None and steps <= MAX_STEPS and controls_ok,
    }


def _row(v: dict) -> str:
    if v["status"] == "missing":
        return f"| {v['seed']} | missing | | | | | | |"
    c = v["controls"]
    return (
        f"| {v['seed']} | {'pass' if v['pass'] else 'fail'} | {v['steps_to_99']} | "
        f"{v['correct']:.3f} | {c['blank']:.3f} | {c['mismatched']:.3f} | "
        f"{c['no_tokens']:.3f} | {v['chance']:.3f} |"
    )


def render(verdicts: list[dict], root: Path) -> str:
    overall = all(v["pass"] for v in verdicts)
    return "\n".join(
        [
            "# G0 report: 32-scene overfit through the runner",
            "",
            f"Runs: `{root}/seed*/` from `configs/g0_qwen3_k3.json` (DECISIONS/0061).",
            "",
            f"Pass rule: every seed reaches {TARGET:.0%} exact match within {MAX_STEPS} steps",
            "(exact match logged every 25 steps), and the blank, mismatched and no-tokens",
            "controls stay at or below chance.",
            "",
            f"**G0: {'PASS' if overall else 'FAIL or incomplete'}**",
            "",
            "| seed | verdict | steps to 99% | correct | blank | mismatched | no-tokens | chance |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
            *[_row(v) for v in verdicts],
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("experiments/g0"))
    parser.add_argument("--out", type=Path, default=Path("reports/g0.md"))
    args = parser.parse_args()
    verdicts = [seed_verdict(args.root, seed) for seed in (0, 1, 2)]
    args.out.write_text(render(verdicts, args.root))
    print(args.out)
    return 0 if all(v["pass"] for v in verdicts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
