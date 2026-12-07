#!/usr/bin/env python3
"""Train, evaluate or measure a projector between a frozen reader and a frozen tower.

    python tools/train.py configs/m1_qwen3_k3.json --mode train --set training.seed=0
    python tools/train.py configs/m1_qwen3_k3.json --mode probe --set probe.steps=20
    python tools/train.py configs/m1_qwen3_k3.json --mode eval --set eval.limit=30

Modes:
    train      train from scratch, checkpoint, then the G1 evaluation
    resume     continue from the checkpoint on disk
    eval       the G1 evaluation of the checkpoint on disk
    probe      time probe.steps steps after probe.warmup; no checkpoint
    sweep      train once per training.sweep_lrs value and compare losses
    precision  bf16 and each speed switch against an fp32 gradient (DECISIONS/0058)

Every config value can be overridden with --set key=value (repeatable; the value is
parsed as JSON, else kept as a string). Outputs: experiments/<run_name>/seed<seed>/
(run.json, metrics.jsonl) and artifacts/<run_name>/seed<seed>/projector.pt.
"""

from __future__ import annotations

import argparse

import torch

from sightline.config import load_config
from sightline.runner import MODES, Session


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", help="JSON run config, e.g. configs/m1_qwen3_k3.json")
    parser.add_argument("--mode", choices=sorted(MODES), default="train")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    print("arch_list:", torch.cuda.get_arch_list())
    props = torch.cuda.get_device_properties(0)
    print("device:", props.name, "memory_gb:", round(props.total_memory / 1e9, 1), flush=True)
    MODES[args.mode](Session.load(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
