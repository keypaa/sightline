#!/usr/bin/env python3
"""Pipeline diagnostics on the 32-conversation overfit (DECISIONS/0090).

    python tools/diagnose_overfit.py configs/m2a_qwen3-4b_k26.json \\
        --set run_name=m2a_overfit32_fmt --set data.limit=32 --set training.lr=3e-5 \\
        --set training.max_steps=500

Needs the overfit's checkpoint (``tools/train.py --mode train`` with the same
overrides). Measures, at init and after training: the loss and greedy answers under
the correct, blank-type and swapped images; the text/visual norm ratio; per-parameter
gradient norms; how much pooled features vary across the 32 photos and five solid
colours; and the tower's token facts. Writes experiments/<run_name>/diagnostics/.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image

from sightline import diagnostics as d
from sightline.backbone import splice
from sightline.config import load_config
from sightline.freezing import assert_frozen
from sightline.generate import generate_with_image
from sightline.objective import answer_only_loss
from sightline.record import RunRecord
from sightline.runner import Session, load_projector_weights

SEED = 0
GREEDY_TOKENS = 16
COLOURS = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}


def say(text: str) -> None:
    print(text, flush=True)


class Probe:
    """The loaded session, its 32 conversations' ids and features, and the trainer."""

    def __init__(self, s: Session) -> None:
        self.s, self.reader, self.tower = s, s.reader, s.tower
        self.conversations = s.dataset.train
        self.rows = s.batches.rows
        self.features = torch.cat([s.batches.cache.get([sha]) for sha, _, _ in self.rows])
        self.trainer = s.trainer()
        self.projector = self.trainer.projector

    def canvas(self, rgb) -> torch.Tensor:
        size = self.tower.canvas
        return self.tower.encode([Image.new("RGB", (size, size), rgb)]).cpu()

    def noise(self) -> torch.Tensor:
        size = self.tower.canvas
        pixels = np.random.default_rng(SEED).integers(0, 256, (size, size, 3), dtype=np.uint8)
        return self.tower.encode([Image.fromarray(pixels)]).cpu()

    def visual(self, features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.projector(features.to(self.s.device).float())

    def row_loss(self, index: int, features: torch.Tensor) -> float:
        _, ids, labels = self.rows[index]
        ids, labels = ids.to(self.s.device), labels.to(self.s.device)
        with torch.no_grad():
            embeds = splice(
                ids, self.visual(features), self.reader.placeholder_id, self.reader.embedding
            )
            logits = self.reader.model(inputs_embeds=embeds).logits
            return float(answer_only_loss(logits[:, :-1].float(), labels[:, 1:]))


def condition_features(p: Probe) -> dict:
    """Per condition, a function from conversation index to its (1, tokens, width) features."""

    blanks = {"white": p.canvas((255, 255, 255)), "black": p.canvas((0, 0, 0)), "noise": p.noise()}
    swap = d.derangement(len(p.rows), SEED)
    conditions = {"correct": lambda i: p.features[i : i + 1]}
    conditions |= {name: (lambda i, f=f: f) for name, f in blanks.items()}
    conditions["zero"] = lambda i: torch.zeros_like(p.features[i : i + 1])
    conditions["swapped"] = lambda i: p.features[swap[i] : swap[i] + 1]
    return conditions


def losses(p: Probe, conditions: dict) -> dict[str, float]:
    n = len(p.rows)
    return {name: sum(p.row_loss(i, f(i)) for i in range(n)) / n for name, f in conditions.items()}


def generations(p: Probe, conditions: dict) -> list[dict]:
    out = []
    for i, conv in enumerate(p.conversations):
        question, expected = conv.messages[0]["content"], conv.messages[1]["content"]
        prompt = p.reader.prompt_ids(question, p.features.shape[1], p.s.device)
        got = {
            name: generate_with_image(
                p.reader, p.projector, prompt, f(i).to(p.s.device), GREEDY_TOKENS
            )
            for name, f in conditions.items()
        }
        out.append({"id": conv.id, "question": question, "expected": expected, **got})
    return out


def norm_ratio(p: Probe) -> dict[str, float]:
    placeholder = p.reader.placeholder_id
    text_ids = torch.cat([ids[ids != placeholder] for _, ids, _ in p.rows]).to(p.s.device)
    text = float(p.reader.embedding[text_ids].float().norm(dim=-1).mean())
    visual = float(p.visual(p.features).norm(dim=-1).mean())
    return {
        "text_embedding_norm": text,
        "visual_token_norm": visual,
        "visual_over_text": visual / text,
    }


def gradients(p: Probe) -> tuple[dict[str, float], bool]:
    p.projector.zero_grad(set_to_none=True)
    p.trainer._accumulate(list(range(len(p.s.batches))))
    norms = d.grad_norms(p.projector)
    frozen = d.any_grad(p.reader.model) or d.any_grad(p.tower.model)
    p.projector.zero_grad(set_to_none=True)
    return norms, frozen


def pooled_cosines(p: Probe, features: torch.Tensor) -> dict[str, dict]:
    with torch.no_grad():
        on_device = features.to(p.s.device).float()
        return {
            "raw": d.pairwise_cosine(on_device.mean(1)),
            "raw_centred": d.centred_cosine(on_device.mean(1)),
            "raw_token": d.token_cosine(on_device),
            "layernorm": d.pairwise_cosine(p.projector.norm(on_device).mean(1)),
            "projector": d.pairwise_cosine(p.visual(features).mean(1)),
        }


def tower_facts(p: Probe) -> dict:
    size = p.tower.canvas
    _, grid = p.tower.preprocess([Image.new("RGB", (size, size), (128, 128, 128))])
    return {
        "grid_thw": grid[0].tolist(),
        "visual_tokens": int(p.features.shape[1]),
        "merge_kernel": list(p.tower.merge_kernel_size),
        "patch_size": p.tower.patch_size,
        "feature_width": int(p.features.shape[2]),
        "tower_width_per_patch": p.tower.width
        // (p.tower.merge_kernel_size[0] * p.tower.merge_kernel_size[1]),
        "module": "MoonViT3dPretrainedModel: encoder.final_layernorm, then tpool_patch_merger",
        "cls_token": False,
        "letterbox_padding": "grey patches inside the canvas, encoded like the image",
    }


def measure(p: Probe, colours: torch.Tensor, stage: str) -> dict:
    """Everything measured at one projector state ("init" or "after")."""

    norms, frozen = gradients(p)
    return {
        f"grads_{stage}": norms,
        f"frozen_have_grads_{stage}": frozen,
        f"norm_ratio_{stage}": norm_ratio(p),
        f"loss_{stage}": losses(p, condition_features(p)),
        f"cosine_photos_{stage}": pooled_cosines(p, p.features),
        f"cosine_colours_{stage}": pooled_cosines(p, colours),
    }


def summarise(init: dict, after: dict) -> dict:
    summary = {**init, **after}
    summary["cosine"] = {
        "photos": {
            **after["cosine_photos_after"],
            "projector_init": init["cosine_photos_init"]["projector"],
        },
        "colours": {
            **after["cosine_colours_after"],
            "projector_init": init["cosine_colours_init"]["projector"],
        },
    }
    summary["loss_after"] = after["loss_after"]
    summary["grads"] = {"init": init["grads_init"], "after": after["grads_after"]}
    summary["frozen_have_grads"] = (
        init["frozen_have_grads_init"] or after["frozen_have_grads_after"]
    )
    summary["reading"] = d.reading(summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    root = cfg.experiment_dir.parent / "diagnostics"
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    s = Session.load(cfg)
    p = Probe(s)
    record = RunRecord(root, config=cfg, runtime=s.runtime(p.projector), outcome="0090 diagnostics")
    record.write()
    colours = torch.cat([p.canvas(rgb) for rgb in COLOURS.values()])
    init = measure(p, colours, "init")
    load_projector_weights(p.trainer, cfg.checkpoint)
    say(f"checkpoint {cfg.checkpoint}, step {p.trainer.step}")
    after = measure(p, colours, "after")
    summary = {"tower": tower_facts(p), "colour_order": list(COLOURS), **summarise(init, after)}
    gens = generations(p, condition_features(p))
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
    assert_frozen(s.reader.model, s.frozen)
    record.gpu_hours = round((time.perf_counter() - started) / 3600, 4)
    record.write()
    record.append_metric({"event": "diagnostics_0090", **summary})
    for key in (
        "tower",
        "reading",
        "loss_init",
        "loss_after",
        "norm_ratio_init",
        "norm_ratio_after",
        "cosine",
    ):
        say(f"{key}: {json.dumps(summary[key])}")
    for g in gens[:8]:
        say(json.dumps(g))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
