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
