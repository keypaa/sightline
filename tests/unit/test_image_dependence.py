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


# DECISIONS/0100: a ladder rung keeps vision on the 79-image bootstrap.


def summary(swap_lo: float, zero_lo: float, none_lo: float) -> dict:
    def ci(lo: float) -> dict:
        return {"mean": lo + 0.1, "lo": lo, "hi": lo + 0.2}

    return {"minus_own": {"swapped": ci(swap_lo), "zeroed": ci(zero_lo), "no_image": ci(none_lo)}}


def test_rung_keeps_vision_on_the_replications_numbers() -> None:
    # 0098: swapped [+1.45, +1.63], zeroed [+5.33, ...], no image [+4.99, ...].
    assert d.rung_verdict(summary(1.453, 5.327, 4.986))["pass"]


@pytest.mark.parametrize(
    ("swap", "zero", "none"), [(0.49, 5.0, 5.0), (1.0, 0.99, 5.0), (1.0, 5.0, 0.99)]
)
def test_rung_fails_when_any_lower_bound_is_short(swap: float, zero: float, none: float) -> None:
    verdict = d.rung_verdict(summary(swap, zero, none))
    assert not verdict["pass"]
    assert set(verdict["checks"]) == {"swapped", "zeroed", "no_image"}


def test_project_feeds_bf16_tower_features_to_an_fp32_mlp2() -> None:
    # The tower emits bf16; mlp2 keeps fp32 weights and has no cast of its own.
    # Training hides this under autocast; the eval runs without it (DECISIONS/0106).
    from sightline.projector import Projector

    torch.manual_seed(0)
    projector = Projector(8, 4)
    features = torch.randn(3, 8).to(torch.bfloat16)
    out = d.project(projector, features, torch.bfloat16)
    assert out.dtype == torch.bfloat16
    expected = projector(features.float()).to(torch.bfloat16)
    assert torch.equal(out, expected)


# DECISIONS/0108: the Q&A set, per answer turn.


def test_turn_nll_splits_a_row_into_its_answer_turns() -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, 8, 5)
    labels = torch.full((1, 8), IGNORE_INDEX)
    labels[0, 2:4] = torch.tensor([1, 2])  # turn 1: positions 2-3
    labels[0, 6:8] = torch.tensor([3, 4])  # turn 2: positions 6-7
    turns = d.turn_nll(logits, labels)
    assert [k for _, k in turns[0]] == [2, 2]
    nll = torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:], reduction="none")
    assert turns[0][0][0] == pytest.approx(float(nll[1:3].sum()), rel=1e-5)
    assert turns[0][1][0] == pytest.approx(float(nll[5:7].sum()), rel=1e-5)


def test_turn_kind_reads_the_question() -> None:
    assert d.turn_kind("What color is the rug?") == "colour"
    assert d.turn_kind("How many dogs are there?") == "count"
    assert d.turn_kind("Is it raining?") == "other"


@pytest.mark.parametrize(("own", "ok"), [(0.722, True), (0.752, True), (0.692, True),
                                         (0.753, False), (0.69, False)])  # fmt: skip
def test_cache_check_is_0722_within_003(own: float, ok: bool) -> None:
    assert d.cache_check(own)["pass"] is ok


def test_untrained_init_is_seeded_and_leaves_the_global_rng_alone() -> None:
    # DECISIONS/0110: the reported init row is reproducible across runs.
    torch.manual_seed(123)
    before = torch.rand(1)
    torch.manual_seed(123)
    a = d.untrained_init(16, 8, None)
    after = torch.rand(1)
    b = d.untrained_init(16, 8, None)
    assert torch.equal(before, after)
    for (name, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(x, y), name
