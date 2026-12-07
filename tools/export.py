#!/usr/bin/env python3
"""Export a trained projector as a model directory, or check an export round-trips.

    python tools/export.py configs/m1v_qwen3_k3.json --set training.seed=0 --out exports/NAME
    python tools/export.py --check exports/NAME

Export reads the run's record (experiments/<run>/seed<N>/) and its evaluated
projector (best.pt when the config selects a checkpoint, else projector.pt).

Check reloads the model from the export alone, answers the run's evaluation split
through ``SightlineVLM.generate``, and passes only when every item's correct or
incorrect matches the run's own G1 result (DECISIONS/0065). It writes a run
record under experiments/<run>/seed<N>/export_check/ and exits 0 only on a pass.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from sightline import g1
from sightline.config import load_config
from sightline.data.batches import load_dataset
from sightline.evaluate import normalise_answer
from sightline.export import compare_correct, write_export
from sightline.record import RunRecord
from sightline.vlm import SightlineVLM


def answer_split(model: SightlineVLM, examples) -> dict[str, list[bool]]:
    """Correct or not per item, per task, in the order G1 scores them."""

    correct: dict[str, list[bool]] = {}
    for example in examples:
        text = model.generate(example.image, example.question, g1.MAX_NEW_TOKENS)
        correct.setdefault(example.task, []).append(normalise_answer(text) == example.answer)
    return correct


def check(path: Path) -> int:
    started = time.perf_counter()
    model = SightlineVLM.from_pretrained(path, device="cuda")
    cfg, expected = model.cfg, model.manifest["g1"]
    dataset = load_dataset(cfg.data.name, cfg.data.seed)
    examples = g1.sample_subset(list(getattr(dataset, expected["eval_split"])), cfg.eval.limit)
    result = compare_correct(expected["correct"], answer_split(model, examples))
    record = RunRecord(cfg.experiment_dir / "export_check", config=cfg, outcome="export round trip")
    record.gpu_hours = round((time.perf_counter() - started) / 3600, 4)
    record.write()
    record.append_metric({"event": "export_check", "export": str(path), **result})
    print(json.dumps(result, indent=2))
    print("ROUND TRIP:", "PASS" if result["identical"] else "FAIL")
    return 0 if result["identical"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", nargs="?", help="the run's JSON config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, help="export directory to write")
    parser.add_argument("--check", type=Path, metavar="DIR", help="check an export instead")
    args = parser.parse_args()
    if args.check is not None:
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA device")
        return check(args.check)
    if args.config is None or args.out is None:
        parser.error("export needs a config and --out")
    manifest = write_export(load_config(args.config, args.set), args.out)
    print(f"exported step {manifest['projector']['step']} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
