"""Likelihood scoring of multiple-choice answers, and the G2 report (DECISIONS/0086).

A choice's score is the mean log-probability of its answer ids (the answer and the
end token, the span training supervises) after the prompt's embeddings: minus the
training objective on that row. The report compares the image condition with the
best of the three image controls on the same items, as G1 does.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from sightline.evaluate import mcnemar, paired_bootstrap, wilson_interval

CONTROLS = ("blank", "mismatched", "no_tokens")
CONDITIONS = ("image", *CONTROLS)


def answer_logprob(
    model, embedding: torch.Tensor, prompt_embeds: torch.Tensor, answer_ids
) -> float:
    """Mean log-probability of ``answer_ids`` (1, n) following ``prompt_embeds`` (1, p, h)."""

    with torch.no_grad():
        answer_embeds = embedding[answer_ids].to(prompt_embeds.dtype)
        embeds = torch.cat([prompt_embeds, answer_embeds], dim=1)
        n = answer_ids.shape[1]
        logits = model(inputs_embeds=embeds, logits_to_keep=n + 1).logits[:, -(n + 1) : -1]
        logprobs = F.log_softmax(logits.float(), dim=-1)
        picked = logprobs.gather(-1, answer_ids.unsqueeze(-1)).squeeze(-1)
    return float(picked.mean())


def predict(scores: Sequence[float]) -> int:
    """The best choice; the lowest index on a tie."""

    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def _accuracy(rows: list[dict], condition: str) -> float:
    return sum(r["correct"][condition] for r in rows) / len(rows)


def _per_task(rows: list[dict]) -> dict[str, dict]:
    tasks: dict[str, list[dict]] = {}
    for row in rows:
        tasks.setdefault(row["task"], []).append(row)
    return {
        task: {
            "n": len(part),
            "chance": sum(1 / r["n_choices"] for r in part) / len(part),
            **{c: round(_accuracy(part, c), 4) for c in CONDITIONS},
        }
        for task, part in tasks.items()
    }


def g2_report(rows: list[dict], *, n_boot: int = 10000, seed: int = 0) -> dict:
    """Pooled accuracies, the best control, the paired bootstrap and the pass flag."""

    accuracy = {c: _accuracy(rows, c) for c in CONDITIONS}
    best = max(CONTROLS, key=lambda c: (accuracy[c], -CONTROLS.index(c)))
    image = torch.tensor([r["correct"]["image"] for r in rows])
    control = torch.tensor([r["correct"][best] for r in rows])
    groups = [r["group"] for r in rows] if "group" in rows[0] else None
    difference = paired_bootstrap(
        (image.float() - control.float()).tolist(), n=n_boot, seed=seed, groups=groups
    )
    return {
        "n": len(rows),
        "accuracy": accuracy,
        "wilson": {
            c: wilson_interval(round(accuracy[c] * len(rows)), len(rows)) for c in CONDITIONS
        },
        "chance": sum(1 / r["n_choices"] for r in rows) / len(rows),
        "best_control": best,
        "difference": difference,
        "mcnemar": mcnemar(image, control),
        "per_task": _per_task(rows),
        "g2_pass": difference["lo"] > 0.0,
    }
