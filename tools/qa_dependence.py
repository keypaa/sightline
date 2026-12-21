#!/usr/bin/env python3
"""Held-out image dependence on M2a's Q&A conversations (DECISIONS/0108).

    PYTHONPATH=src python tools/qa_dependence.py <config> --set data.root=... [--set ...]

Scores every conversation of ``split_val_cap3`` with the run's projector (``run_name``
names its checkpoint) under own, swapped (the cyclic next conversation's image), zeroed
and no image, over every answer token and its end token, as in training. Reports one
token-mean CE per condition, a bootstrap of per-conversation differences, the same by
turn kind (colour, count, other), and 0108's cache check. Writes
experiments/<run_name>/qa_dependence/seed<N>/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# The sibling tool, whatever the interpreter puts on sys.path (the box sets PYTHONSAFEPATH).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_dependence import MICRO, Graft, right_pad, say  # noqa: E402

from sightline import image_dependence as d  # noqa: E402
from sightline.backbone import splice_ragged  # noqa: E402
from sightline.config import load_config  # noqa: E402
from sightline.data.conversations import load_split  # noqa: E402
from sightline.evaluate import paired_bootstrap  # noqa: E402
from sightline.freezing import assert_frozen  # noqa: E402
from sightline.record import RunRecord  # noqa: E402

SPLIT = "val_cap3"
CONDITIONS = ("own", "swapped", "zeroed", "no_image")


def segment(condition: str, k: int, own: list, swap: list) -> torch.Tensor | None:
    if condition == "own":
        return own[k]
    if condition == "swapped":
        return swap[k]
    return torch.zeros_like(own[k]) if condition == "zeroed" else None


def embeds_for(g: Graft, ids: torch.Tensor, segs: list) -> torch.Tensor:
    if segs[0] is None:
        return g.reader.embedding[ids]
    counts = tuple(len(s) for s in segs)
    return splice_ragged(ids, torch.cat(segs), counts, g.reader.placeholder_id, g.reader.embedding)


@torch.no_grad()
def score(g: Graft, messages: list, condition: str, own: list, swap: list) -> list:
    """Per conversation, the (summed NLL, tokens) of each answer turn."""

    out = []
    for start in range(0, len(messages), MICRO):
        chunk = range(start, min(start + MICRO, len(messages)))
        segs = [segment(condition, k, own, swap) for k in chunk]
        n = 0 if segs[0] is None else len(segs[0])
        rows = [g.reader.conversation_ids(messages[k], n, "cpu") for k in chunk]
        pairs = [(ids[0], labels[0]) for ids, labels in rows]
        ids, labels, mask = (t.to(g.device) for t in right_pad(pairs, g.reader.tok.pad_token_id))
        logits = g.reader.model(inputs_embeds=embeds_for(g, ids, segs), attention_mask=mask).logits
        out += d.turn_nll(logits, labels)
    return out


def flat_mean(turns: list) -> float:
    return d.token_mean([s for s, _ in turns], [k for _, k in turns])


def kind_table(per: dict, kinds: list[list[str]], kind: str) -> dict:
    """Token-mean CE per condition over one kind's turns, and per-turn differences to own."""

    picked = [(i, t) for i, ks in enumerate(kinds) for t, k in enumerate(ks) if k == kind]
    groups = [i for i, _ in picked]
    out = {"n_turns": len(picked), "ce": {}, "minus_own": {}}
    for c in CONDITIONS:
        out["ce"][c] = flat_mean([per[c][i][t] for i, t in picked])
        diff = [per[c][i][t][0] / per[c][i][t][1] - per["own"][i][t][0] / per["own"][i][t][1]
                for i, t in picked]  # fmt: skip
        out["minus_own"][c] = paired_bootstrap(diff, groups=groups) if picked else None
    return out


def summarise(per: dict, kinds: list[list[str]]) -> dict:
    conv = {c: [flat_mean(turns) for turns in per[c]] for c in CONDITIONS}
    out = {"n_conversations": len(kinds), "ce": {}, "minus_own": {}}
    for c in CONDITIONS:
        out["ce"][c] = flat_mean([t for turns in per[c] for t in turns])
        diff = [a - b for a, b in zip(conv[c], conv["own"], strict=True)]
        out["minus_own"][c] = paired_bootstrap(diff)
    out["by_kind"] = {k: kind_table(per, kinds, k) for k in ("colour", "count", "other")}
    out["cache_check"] = d.cache_check(out["ce"]["own"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    root = cfg.experiment_dir.parent / "qa_dependence" / f"seed{cfg.training.seed}"
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    g = Graft(cfg)
    say(f"projector from {cfg.checkpoint}, step {g.step}")
    runtime = {"projector_step": g.step}
    record = RunRecord(root, config=cfg, runtime=runtime, outcome="qa_dependence")
    record.write()
    convs = load_split(cfg.data, SPLIT)
    messages = [c.messages for c in convs]
    kinds = [[d.turn_kind(m["content"]) for m in ms[0::2]] for ms in messages]
    own = [g.visual(g.features(c.image()), g.trained) for c in convs]
    per = {c: score(g, messages, c, own, d.cyclic(own)) for c in CONDITIONS}
    if any(len(t) != len(k) for t, k in zip(per["own"], kinds, strict=True)):
        raise SystemExit("a conversation's supervised runs do not match its answer turns")
    summary = summarise(per, kinds)
    rows = [{"id": c.id, "kinds": k, **{n: per[n][i] for n in CONDITIONS}}
            for i, (c, k) in enumerate(zip(convs, kinds, strict=True))]  # fmt: skip
    (root / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert_frozen(g.reader.model, g.frozen)
    record.gpu_hours = round((time.perf_counter() - started) / 3600, 4)
    record.write()
    record.append_metric({"event": "frozen_hash", "ok": True, "n_tensors": len(g.frozen)})
    for c in CONDITIONS:
        m = summary["minus_own"][c]
        ci = f"{m['mean']:+.4f} [{m['lo']:+.4f}, {m['hi']:+.4f}]"
        say(f"qa  {c:9s} CE {summary['ce'][c]:.4f}  - own {ci}")
    say(json.dumps({"cache_check": summary["cache_check"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
