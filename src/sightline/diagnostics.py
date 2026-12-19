"""Pipeline diagnostics after G2's failure (DECISIONS/0090, 0092).

Small pure helpers for ``tools/diagnose_overfit.py``: how similar pooled features
are across images, a seeded derangement for the swapped-image control, per-parameter
gradient norms, and the reading 0090 froze before the run.
"""

from __future__ import annotations

import math
import random

import torch

FEATURE_BUG_COSINE = 0.99
IMAGE_USE_FACTOR = 10.0
BLANKS = ("white", "black", "noise", "zero")


def pairwise_cosine(pooled: torch.Tensor) -> dict[str, float]:
    """Mean and minimum cosine over distinct pairs of rows of ``pooled`` (n, d)."""

    unit = torch.nn.functional.normalize(pooled.float(), dim=-1)
    sims = unit @ unit.T
    n = sims.shape[0]
    off = sims[~torch.eye(n, dtype=torch.bool, device=sims.device)]
    return {"mean": float(off.mean()), "min": float(off.min())}


def centred_cosine(pooled: torch.Tensor) -> dict[str, float]:
    """``pairwise_cosine`` after removing the mean row: ignores a component every image shares."""

    rows = pooled.float()
    return pairwise_cosine(rows - rows.mean(0, keepdim=True))


def token_cosine(features: torch.Tensor) -> dict[str, float]:
    """Cosine between images position by position, ``features`` (n, tokens, d).

    For each pair of images, the mean over tokens of the cosine at the same token;
    then the mean and minimum over pairs.
    """

    unit = torch.nn.functional.normalize(features.float(), dim=-1)
    sims = torch.einsum("itd,jtd->ij", unit, unit) / unit.shape[1]
    n = sims.shape[0]
    off = sims[~torch.eye(n, dtype=torch.bool, device=sims.device)]
    return {"mean": float(off.mean()), "min": float(off.min())}


def derangement(n: int, seed: int) -> list[int]:
    """A seeded permutation of range(n) with no fixed point: a cyclic shift of a shuffle."""

    order = list(range(n))
    random.Random(seed).shuffle(order)
    perm = [0] * n
    for position, i in enumerate(order):
        perm[i] = order[(position + 1) % n]
    return perm


def grad_norms(module: torch.nn.Module) -> dict[str, float]:
    """L2 norm of each trainable parameter's gradient (0.0 when it has none)."""

    return {
        name: float(p.grad.float().norm()) if p.grad is not None else 0.0
        for name, p in module.named_parameters()
        if p.requires_grad
    }


def any_grad(module: torch.nn.Module) -> bool:
    return any(p.grad is not None for p in module.parameters())


def _healthy(norms: dict[str, float]) -> bool:
    return all(math.isfinite(v) and v > 0.0 for v in norms.values())


def reading(summary: dict) -> dict[str, bool]:
    """0090's frozen flags, from the summary the tool writes."""

    cosine, loss = summary["cosine"], summary["loss_after"]
    best_blank = min(loss[b] for b in BLANKS)
    floor = IMAGE_USE_FACTOR * loss["correct"]
    grads_ok = all(_healthy(norms) for norms in summary["grads"].values())
    return {
        "feature_bug": cosine["photos"]["raw"]["mean"] > FEATURE_BUG_COSINE,
        "colour_lost_in_tower": cosine["colours"]["raw"]["min"] > FEATURE_BUG_COSINE,
        "image_used_by_overfit": loss["swapped"] >= floor and best_blank >= floor,
        "gradient_bug": not grads_ok or summary["frozen_have_grads"],
    }
