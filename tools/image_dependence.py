#!/usr/bin/env python3
"""Held-out image dependence: gate 2 of the replication (0096) and the ladder rule (0100).

    PYTHONPATH=src python tools/image_dependence.py configs/replicate_qwen3-8b_k26.json

Scores fixed val images (``configs/replicate_eval_rows.json``: 0098's 79 images, one
token count) under each condition in ``sightline.image_dependence``, in the run's own
prompt format. Gate 2: one batched cross-entropy per condition on the first 32, caption
0. The ladder rule: paired bootstrap, clustered by image, on all 79 × 5 captions.
Also greedy captions on the 5 demo images. Writes
experiments/<run_name>/image_dependence/seed<N>/. Exits 0 only when the rung keeps vision.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from sightline import image_dependence as d
from sightline.backbone import splice_ragged
from sightline.config import Config, load_config
from sightline.data import coco_captions as cc
from sightline.evaluate import paired_bootstrap
from sightline.freezing import assert_frozen, freeze, parameter_hashes
from sightline.objective import IGNORE_INDEX
from sightline.projector import KimiProjector, build_projector
from sightline.reader import load_reader
from sightline.record import RunRecord
from sightline.vision import load_tower

MICRO = 16
MAX_NEW = 40


def say(text: str) -> None:
    print(text, flush=True)


@dataclass
class Item:
    image: int  # position in the image list
    caption: str


class Graft:
    """The frozen reader and tower, the trained projector and the untrained init."""

    def __init__(self, cfg: Config, device: str = "cuda") -> None:
        self.reader = load_reader(cfg.reader, device)
        freeze(self.reader.model)
        self.frozen = parameter_hashes(self.reader.model)
        self.tower = load_tower(cfg.tower, device)
        self.trained = build_projector(cfg.projector, self.tower.width, self.reader.hidden_size)
        state = torch.load(cfg.checkpoint, weights_only=False, map_location="cpu")
        self.trained.load_state_dict(state["projector"])
        self.step = int(state["step"])
        init = KimiProjector(
            self.tower.width, self.reader.hidden_size, init_file=cfg.projector.init_file
        )
        self.init = init
        for p in (self.trained, self.init):
            p.to(device).eval()
        self.device = device

    @torch.no_grad()
    def features(self, image: Image.Image) -> torch.Tensor:
        return self.tower.encode_one(image)

    @torch.no_grad()
    def visual(self, features: torch.Tensor, projector) -> torch.Tensor:
        return d.project(projector, features, self.reader.embedding.dtype)

    def ids(self, n_visual: int | None, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = self.reader.prompt_list(cc.QUESTION, n_visual)
        answer = self.reader.answer_ids(caption, "cpu")[0].tolist()
        labels = [IGNORE_INDEX] * len(prompt) + answer
        return torch.tensor(prompt + answer), torch.tensor(labels)


def right_pad(rows: list[tuple[torch.Tensor, torch.Tensor]], pad: int):
    """The snapshot's ``_pad_rows``: right padding with ``pad``, labels -100, a mask."""

    length = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), length), pad, dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    mask = torch.zeros_like(ids)
    for k, (i, lab) in enumerate(rows):
        ids[k, : len(i)], labels[k, : len(lab)], mask[k, : len(i)] = i, lab, 1
    return ids, labels, mask


def slots(condition: str, n: int) -> int | None:
    return {"no_image": 0, "text_only": None}.get(condition, n)


def segments(condition: str, items: list[Item], own, swap, init) -> list[torch.Tensor] | None:
    table = {
        "own": lambda i: own[i],
        "swapped": lambda i: swap[i],
        "zeroed": lambda i: torch.zeros_like(own[i]),
        "init": lambda i: init[i],
    }
    pick = table.get(condition)
    return None if pick is None else [pick(item.image) for item in items]


@torch.no_grad()
def score(g: Graft, items: list[Item], condition: str, n: int, visuals) -> list[tuple[float, int]]:
    """(summed NLL, tokens) per row, in micro-batches."""

    out = []
    for start in range(0, len(items), MICRO):
        chunk = items[start : start + MICRO]
        rows = [g.ids(slots(condition, n), item.caption) for item in chunk]
        ids, labels, mask = (t.to(g.device) for t in right_pad(rows, g.reader.tok.pad_token_id))
        segs = segments(condition, chunk, *visuals)
        embeds = g.reader.embedding[ids]
        if segs is not None:
            flat = torch.cat(segs)
            counts = (len(s) for s in segs)
            embeds = splice_ragged(
                ids, flat, tuple(counts), g.reader.placeholder_id, g.reader.embedding
            )
        logits = g.reader.model(inputs_embeds=embeds, attention_mask=mask).logits
        sums, counts = d.row_nll(logits, labels)
        out += list(zip(sums.tolist(), counts.tolist(), strict=True))
    return out


def held_out_images(g: Graft, cfg: Config, path: str) -> tuple[list[int], int]:
    """The fixed eval images (0100), checked to share one token count so the swap is exact."""

    rows = json.loads(Path(path).read_text())["rows"]
    counts = {
        g.tower.n_visual_tokens(g.tower.cpu_inputs(cc.open_image(cfg.data.root, r))[1])
        for r in rows
    }
    if len(counts) != 1:
        raise SystemExit(f"eval images have token counts {sorted(counts)}: the swap is not exact")
    return rows, counts.pop()


def visual_sets(g: Graft, cfg: Config, rows: list[int]):
    feats = [g.features(cc.open_image(cfg.data.root, r)) for r in rows]
    own = [g.visual(f, g.trained) for f in feats]
    return own, d.cyclic(own), [g.visual(f, g.init) for f in feats]


def gate(g: Graft, cfg: Config, rows: list[int], n: int) -> dict:
    index = {r["row"]: r for r in cc.load_index(cfg.data.root)}
    chosen = rows[: cc.N_GATE]
    items = [Item(i, cc.caption(index[r], 0)) for i, r in enumerate(chosen)]
    visuals = visual_sets(g, cfg, chosen)
    ce = {}
    for c in d.CONDITIONS:
        scored = score(g, items, c, n, visuals)
        ce[c] = d.token_mean([s for s, _ in scored], [k for _, k in scored])
        say(f"gate  {c:9s} CE {ce[c]:.4f}")
    return {"n_images": len(items), "n_visual": n, "ce": ce, **d.gate_verdict(ce)}


def reported(g: Graft, cfg: Config, rows: list[int], n: int) -> tuple[dict, list[dict]]:
    index = {r["row"]: r for r in cc.load_index(cfg.data.root)}
    items = [Item(i, cc.caption(index[r], c)) for i, r in enumerate(rows) for c in range(5)]
    visuals = visual_sets(g, cfg, rows)
    per = {c: [s / k for s, k in score(g, items, c, n, visuals)] for c in d.CONDITIONS}
    groups = [item.image for item in items]
    summary = {"n_rows": len(items), "n_images": len(rows), "mean": {}, "minus_own": {}}
    for c in d.CONDITIONS:
        summary["mean"][c] = sum(per[c]) / len(items)
        diff = [a - b for a, b in zip(per[c], per["own"], strict=True)]
        summary["minus_own"][c] = paired_bootstrap(diff, groups=groups)
    rows_out = [
        {"image_row": rows[it.image], "caption": it.caption, **{c: per[c][k] for c in d.CONDITIONS}}
        for k, it in enumerate(items)
    ]
    return summary, rows_out


@torch.no_grad()
def generate(g: Graft, embeds: torch.Tensor) -> str:
    end = g.reader.tok.convert_tokens_to_ids("<|im_end|>")
    out = g.reader.model.generate(
        inputs_embeds=embeds, attention_mask=torch.ones(embeds.shape[:2], device=g.device),
        max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.1,
        pad_token_id=g.reader.tok.pad_token_id, eos_token_id=end,
    )  # fmt: skip
    return g.reader.tok.decode(out[0], skip_special_tokens=True).strip()


def caption(g: Graft, image: Image.Image | None) -> str:
    if image is None:
        ids = torch.tensor([g.reader.prompt_list(cc.QUESTION, None)], device=g.device)
        return generate(g, g.reader.embedding[ids])
    visual = g.visual(g.features(image), g.trained)
    ids = torch.tensor([g.reader.prompt_list(cc.QUESTION, len(visual))], device=g.device)
    embeds = splice_ragged(ids, visual, (len(visual),), g.reader.placeholder_id, g.reader.embedding)
    return generate(g, embeds)


def demo(g: Graft, cfg: Config) -> list[dict]:
    meta = json.loads((Path(cfg.data.root) / "demo" / "meta.json").read_text())
    out = [
        {"image": Path(m["path"]).name, "caption": caption(g, Image.open(m["path"]))} for m in meta
    ]
    out.append({"image": None, "caption": caption(g, None)})
    for row in out:
        say(f"demo  {row['image']}: {row['caption']}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--rows", default="configs/replicate_eval_rows.json")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    root = cfg.experiment_dir.parent / "image_dependence" / f"seed{cfg.training.seed}"
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    g = Graft(cfg)
    say(f"projector from {cfg.checkpoint}, step {g.step}")
    record = RunRecord(
        root, config=cfg, runtime={"projector_step": g.step}, outcome="image_dependence"
    )
    record.write()
    rows, n = held_out_images(g, cfg, args.rows)
    report = {"gate": gate(g, cfg, rows, n)}
    report["all"], per_row = reported(g, cfg, rows, n)
    report["rung"] = d.rung_verdict(report["all"])
    report["demo"] = demo(g, cfg)
    (root / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per_row))
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    assert_frozen(g.reader.model, g.frozen)
    record.gpu_hours = round((time.perf_counter() - started) / 3600, 4)
    record.write()
    record.append_metric({"event": "frozen_hash", "ok": True, "n_tensors": len(g.frozen)})
    record.append_metric({"event": "image_dependence", **report["gate"]})
    say(json.dumps({"gate2_pass": report["gate"]["pass"], "delta": report["gate"]["delta"]}))
    say(json.dumps({"rung_keeps_vision": report["rung"]["pass"], **report["rung"]["checks"]}))
    return 0 if report["rung"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
