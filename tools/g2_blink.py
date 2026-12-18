#!/usr/bin/env python3
"""G2 for one seed: BLINK's single-image val tasks, scored by likelihood (DECISIONS/0086).

    python tools/g2_blink.py configs/m2a_qwen3-4b_k26.json --set training.seed=0
    python tools/g2_blink.py configs/m2a_qwen3-4b_k26.json --limit 24     # smoke, no verdict

Every item is scored four ways with the trained projector: its own image, the blank
canvas, a mismatched image of the same task, and no image tokens. G2 passes when the
paired bootstrap of image minus the best control has a lower bound above 0. The
held-out answer loss on ``split_val_cap3`` (image and blank) is reported, not gated.
Outputs: experiments/<run_name>/g2/seed<N>/ (run.json, metrics.jsonl, items.jsonl,
summary.json). Exits 0 only on a pass.

``--instrument coco_test`` runs the same scoring on the count and colour turns of the
cap-3 test split instead (DECISIONS/0088): a diagnostic per set, with the bootstrap
resampling conversations, written to g2_indist/seed<N>/. It has no pass flag.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from sightline.backbone import splice
from sightline.config import Config, load_config
from sightline.data.conversations import conversation_session, load_split
from sightline.freezing import assert_frozen, freeze, parameter_hashes
from sightline.likelihood import CONDITIONS, answer_logprob, g2_report, predict
from sightline.m2a import blink, indist
from sightline.m2a.benchmarks import PINS
from sightline.objective import answer_only_loss
from sightline.projector import build_projector
from sightline.reader import load_reader
from sightline.record import RunRecord
from sightline.vision import load_tower

PARTNER_SEED = 0
VAL_SPLIT = "val_cap3"
TEST_SPLIT = "test_cap3"


def say(text: str) -> None:
    print(text, flush=True)


def fetch_blink(root: Path) -> Path:
    """The six val parquet files at the pinned revision (0070), about 60 MB."""

    from huggingface_hub import hf_hub_download

    repo, revision, _ = PINS["BLINK"]
    for task in blink.SINGLE_IMAGE_TASKS:
        name = f"{task}/val-00000-of-00001.parquet"
        hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=root)
    return root


def take(items: list, limit: int | None) -> list:
    """All items, or the first ``limit // 6`` of each task for a smoke run."""

    if not limit:
        return items
    per_task = max(2, limit // len(blink.SINGLE_IMAGE_TASKS))
    kept, seen = [], {}
    for item in items:
        seen[item.task] = seen.get(item.task, 0) + 1
        if seen[item.task] <= per_task:
            kept.append(item)
    return kept


class Models:
    """The frozen reader and tower, and the trained projector from the checkpoint."""

    def __init__(self, cfg: Config, device: str = "cuda") -> None:
        self.reader = load_reader(cfg.reader, device)
        freeze(self.reader.model)
        self.frozen = parameter_hashes(self.reader.model)
        self.tower = load_tower(cfg.tower, device)
        self.projector = build_projector(cfg.projector, self.tower.width, self.reader.hidden_size)
        state = torch.load(cfg.checkpoint, weights_only=False, map_location="cpu")
        self.projector.load_state_dict(state["projector"])
        self.projector.to(device).float().eval()
        self.step = int(state["step"])
        self.device = device

    def visual(self, features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.projector(features.to(self.device).float())


def condition_embeds(m: Models, item, features: dict, partner: int, i: int) -> dict:
    """The prompt embeddings of one item under each condition."""

    reader = m.reader
    prompt = reader.prompt_ids(item.question, features["own"].shape[1], m.device)
    text = reader.prompt_ids(item.question, 0, m.device)

    def spliced(f: torch.Tensor) -> torch.Tensor:
        return splice(prompt, m.visual(f), reader.placeholder_id, reader.embedding)

    return {
        "image": spliced(features["own"][i : i + 1]),
        "blank": spliced(features["blank"]),
        "mismatched": spliced(features["own"][partner : partner + 1]),
        "no_tokens": reader.embedding[text],
    }


def score_item(m: Models, item, embeds: dict) -> dict:
    answers = [m.reader.answer_ids(choice, m.device) for choice in item.choices]
    scores = {
        c: [answer_logprob(m.reader.model, m.reader.embedding, embeds[c], a) for a in answers]
        for c in CONDITIONS
    }
    row = {
        "id": item.id,
        "task": item.task,
        "n_choices": len(item.choices),
        "gold": item.answer,
        "scores": scores,
        "correct": {c: predict(s) == item.answer for c, s in scores.items()},
    }
    if hasattr(item, "group"):
        row["group"] = item.group
    return row


def score_items(m: Models, items: list, canvas: int, partners: dict[int, int]) -> list[dict]:
    started = time.perf_counter()
    features = {
        "own": torch.cat([m.tower.encode([item.image()]).cpu() for item in items]),
        "blank": m.tower.encode([Image.new("RGB", (canvas, canvas), (255, 255, 255))]).cpu(),
    }
    say(f"encoded {len(items)} images in {time.perf_counter() - started:.0f} s")
    rows = []
    for i, item in enumerate(items):
        rows.append(score_item(m, item, condition_embeds(m, item, features, partners[i], i)))
        if (i + 1) % 100 == 0:
            say(f"scored {i + 1}/{len(items)}")
    return rows


def batch_loss(m: Models, batch, features: torch.Tensor) -> float:
    with torch.no_grad():
        spliced = splice(
            batch.input_ids, m.visual(features), m.reader.placeholder_id, m.reader.embedding
        )
        logits = m.reader.model(inputs_embeds=spliced, attention_mask=batch.attention_mask).logits
        return float(answer_only_loss(logits[:, :-1].float(), batch.labels[:, 1:]))


def held_out_loss(m: Models, cfg: Config, canvas: int, limit: int | None) -> dict:
    """Mean answer loss over the val split's micro-batches, with the image and blank."""

    _, batches = conversation_session(cfg, m.reader, m.tower, m.device)
    blank = m.tower.encode([Image.new("RGB", (canvas, canvas), (255, 255, 255))])
    n = min(len(batches), limit or len(batches))
    image, blanked = [], []
    for index in range(n):
        batch = batches[index]
        image.append(batch_loss(m, batch, batch.features))
        blanked.append(batch_loss(m, batch, blank.expand_as(batch.features)))
    return {
        "split": cfg.data.split,
        "micro_batches": n,
        "image": sum(image) / n,
        "blank": sum(blanked) / n,
        "blank_minus_image": (sum(blanked) - sum(image)) / n,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--blink-dir", default="artifacts/benchmarks/BLINK")
    parser.add_argument("--limit", type=int, default=None, help="smoke run: no verdict")
    parser.add_argument("--instrument", choices=("blink", "coco_test"), default="blink")
    return parser.parse_args()


def run_blink(m: Models, args, cfg: Config) -> tuple[dict, list[dict]]:
    """G2 proper (0086): BLINK, one pooled report with the pass flag, and the held-out loss."""

    items = take(blink.load_items(fetch_blink(Path(args.blink_dir))), args.limit)
    rows = score_items(m, items, cfg.tower.canvas, blink.partners(items, PARTNER_SEED))
    report = g2_report(rows)
    val_cfg = load_config(args.config, [*args.set, f"data.split={VAL_SPLIT}"])
    report["held_out_loss"] = held_out_loss(m, val_cfg, cfg.tower.canvas, args.limit)
    say(json.dumps({k: report[k] for k in ("n", "accuracy", "best_control", "difference")}))
    say(json.dumps(report["held_out_loss"]))
    return report, rows


def run_coco_test(m: Models, args, cfg: Config) -> tuple[dict, list[dict]]:
    """The 0088 diagnostic: one report per set, bootstrapped by conversation."""

    conversations = load_split(cfg.data, TEST_SPLIT)
    items = take(indist.count_items(conversations) + indist.colour_items(conversations), args.limit)
    rows = score_items(m, items, cfg.tower.canvas, indist.partners(items, PARTNER_SEED))
    report = {task: g2_report([r for r in rows if r["task"] == task]) for task in indist.SETS}
    for task, part in report.items():
        keys = ("n", "accuracy", "best_control", "difference")
        say(json.dumps({"set": task, **{k: part[k] for k in keys}}))
    report["g2_pass"] = None
    return report, rows


INSTRUMENTS = {"blink": ("g2", run_blink), "coco_test": ("g2_indist", run_coco_test)}


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config, args.set)
    folder, run = INSTRUMENTS[args.instrument]
    root = cfg.experiment_dir.parent / folder / f"seed{cfg.training.seed}"
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    m = Models(cfg)
    say(f"projector from {cfg.checkpoint}, step {m.step}")
    record = RunRecord(root, config=cfg, runtime={"projector_step": m.step}, outcome=folder)
    record.write()
    report, rows = run(m, args, cfg)
    report["smoke"] = bool(args.limit)
    write_jsonl(root / "items.jsonl", rows)
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    assert_frozen(m.reader.model, m.frozen)
    record.gpu_hours = round((time.perf_counter() - started) / 3600, 4)
    record.write()
    record.append_metric({"event": "frozen_hash", "ok": True, "n_tensors": len(m.frozen)})
    record.append_metric({"event": folder, "seed": cfg.training.seed, **report})
    return 0 if report["g2_pass"] and not args.limit else 1


if __name__ == "__main__":
    raise SystemExit(main())
