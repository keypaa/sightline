"""The replication's image-dependence measure and its frozen gate (DECISIONS/0096).

The same captions under the same prompt, scored with different contents in the visual
slots: the image's own tokens, the next image's (cyclic, same token count), zeros, no
slots, no vision block at all, and the untrained init. Gate 2 uses one cross-entropy
per condition over every caption token of the 32 held-out rows, as the snapshot's
``image_dependence`` does; the per-row values feed the reported bootstrap.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sightline.objective import IGNORE_INDEX

CONDITIONS = ("own", "swapped", "zeroed", "no_image", "text_only", "init")
REMOVALS = ("zeroed", "no_image", "text_only")
OWN_RANGE = (1.8, 2.4)
SWAP_MARGIN = 1.0
REMOVAL_MARGIN = 3.0


def cyclic(items: list) -> list:
    """Item i gets item i+1's, the last gets the first's: the snapshot's swap."""

    return items[1:] + items[:1]


def project(projector, features: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Projector output in the reader's dtype, from features cast to the projector's.

    Without autocast, bf16 tower features meet fp32 weights; ``mlp2`` has no cast of
    its own (DECISIONS/0106).
    """
    return projector(features.to(next(projector.parameters()).dtype)).to(dtype)


def row_nll(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row summed next-token NLL over supervised labels, and the token counts."""

    shifted = labels[:, 1:]
    nll = F.cross_entropy(
        logits[:, :-1].float().transpose(1, 2), shifted, ignore_index=IGNORE_INDEX, reduction="none"
    )
    mask = shifted != IGNORE_INDEX
    return (nll * mask).sum(dim=1), mask.sum(dim=1)


def token_mean(sums: list[float], counts: list[int]) -> float:
    """One cross-entropy over every token of every row (HF's batched ``labels`` loss)."""

    return float(sum(sums) / sum(counts))


def gate_verdict(ce: dict[str, float]) -> dict:
    """Gate 2 of 0096: own in range, swap costs >= 1 nat, each removal >= 3 nats."""

    own = ce["own"]
    lo, hi = OWN_RANGE
    checks = {
        "own_in_range": lo <= own <= hi,
        "swapped": ce["swapped"] - own >= SWAP_MARGIN,
        **{name: ce[name] - own >= REMOVAL_MARGIN for name in REMOVALS},
    }
    return {
        "checks": checks,
        "delta": {k: v - own for k, v in ce.items()},
        "pass": all(checks.values()),
    }


RUNG_MARGINS = {"swapped": 0.5, "zeroed": 1.0, "no_image": 1.0}


def rung_verdict(summary: dict) -> dict:
    """0100: a ladder rung keeps vision when each bootstrap lower bound clears its margin."""

    checks = {c: summary["minus_own"][c]["lo"] >= m for c, m in RUNG_MARGINS.items()}
    return {"checks": checks, "margins": RUNG_MARGINS, "pass": all(checks.values())}


# DECISIONS/0108: the Q&A set (M2a's val_cap3), scored per answer turn.

CACHE_OWN, CACHE_TOLERANCE = 0.722, 0.03  # 0094's held-out image loss
EPS = 1e-9


def turn_nll(logits: torch.Tensor, labels: torch.Tensor) -> list[list[tuple[float, int]]]:
    """Per row, (summed NLL, tokens) for each run of supervised labels: one per answer turn."""

    shifted = labels[:, 1:]
    nll = F.cross_entropy(
        logits[:, :-1].float().transpose(1, 2), shifted, ignore_index=IGNORE_INDEX, reduction="none"
    )
    masks = (shifted != IGNORE_INDEX).tolist()
    return [_runs(n, m) for n, m in zip(nll.tolist(), masks, strict=True)]


def _runs(nll: list[float], mask: list[bool]) -> list[tuple[float, int]]:
    out, previous = [], False
    for value, supervised in zip(nll, mask, strict=True):
        if supervised and not previous:
            out.append((0.0, 0))
        if supervised:
            total, count = out[-1]
            out[-1] = (total + value, count + 1)
        previous = supervised
    return out


def turn_kind(question: str) -> str:
    """colour, count or other: 0089 found colours carry no image information in M2a."""

    lowered = question.lower()
    if lowered.startswith("what color"):
        return "colour"
    return "count" if lowered.startswith("how many") else "other"


def cache_check(own: float) -> dict:
    """0108: m2a_fmt's live own-image CE reproduces 0094's cached-feature value."""

    return {
        "own": own,
        "expected": CACHE_OWN,
        "tolerance": CACHE_TOLERANCE,
        "pass": abs(own - CACHE_OWN) <= CACHE_TOLERANCE + EPS,
    }


INIT_SEED = 0


def untrained_init(input_width: int, reader_width: int, init_file: str | None):
    """The untrained ``KimiProjector`` the init row scores, built under a fixed seed (0110).

    The RNG is forked, so building it moves no other random stream.
    """
    from sightline.projector import KimiProjector

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(INIT_SEED)
        return KimiProjector(input_width, reader_width, init_file=init_file)
