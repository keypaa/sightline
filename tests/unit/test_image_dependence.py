"""The replication's image-dependence measure and gate (DECISIONS/0096)."""

from __future__ import annotations

import math

import pytest
import torch

from sightline import image_dependence as d
from sightline.objective import IGNORE_INDEX


def test_cyclic_swap_gives_each_item_the_next() -> None:
    assert d.cyclic([1, 2, 3]) == [2, 3, 1]


def test_row_nll_matches_hfs_shifted_loss() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 3, 4, 1], [IGNORE_INDEX, 2, 2, 0, 0]])
    labels[1, 4] = IGNORE_INDEX
    sums, counts = d.row_nll(logits, labels)
    assert counts.tolist() == [3, 3]
    # HF: mean over every supervised token of the batch, labels shifted by one.
    hf = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX
    )
    assert d.token_mean(sums.tolist(), counts.tolist()) == pytest.approx(float(hf), rel=1e-5)


def ce(own: float, swap: float, removal: float) -> dict[str, float]:
    return {"own": own, "swapped": swap, "zeroed": removal, "no_image": removal,
            "text_only": removal, "init": removal}  # fmt: skip


def test_gate_passes_on_the_snapshots_numbers() -> None:
    # Their table: own 2.035, swapped +1.37, zeroed / no image / text-only about +5.
    verdict = d.gate_verdict(ce(2.035, 3.405, 7.0))
    assert verdict["pass"] and verdict["delta"]["swapped"] == pytest.approx(1.37)


@pytest.mark.parametrize(
    ("own", "swap", "removal"),
    [(1.7, 3.0, 6.0), (2.5, 4.0, 6.0), (2.0, 2.9, 6.0), (2.0, 3.5, 4.9)],
)
def test_gate_fails_when_any_check_fails(own: float, swap: float, removal: float) -> None:
    assert not d.gate_verdict(ce(own, swap, removal))["pass"]
    assert not math.isnan(own)
