"""Pipeline diagnostics (DECISIONS/0090, 0092): cosines, derangement, gradients, reading."""

from __future__ import annotations

import math

import pytest
import torch

from sightline import diagnostics as d


def test_pairwise_cosine_of_identical_and_orthogonal_vectors() -> None:
    same = torch.ones(4, 3)
    assert d.pairwise_cosine(same) == pytest.approx({"mean": 1.0, "min": 1.0})
    eye = torch.eye(3)
    assert d.pairwise_cosine(eye) == pytest.approx({"mean": 0.0, "min": 0.0})


def test_centred_cosine_removes_a_shared_component() -> None:
    # Two orthogonal directions on top of a large shared offset: raw cosine is near 1,
    # centred cosine sees the opposite deviations (DECISIONS/0092).
    shared = torch.full((2, 4), 10.0)
    rows = shared + torch.tensor([[1.0, 0, 0, 0], [-1.0, 0, 0, 0]])
    assert d.pairwise_cosine(rows)["mean"] > 0.99
    assert d.centred_cosine(rows) == pytest.approx({"mean": -1.0, "min": -1.0})


def test_token_cosine_compares_images_token_by_token() -> None:
    a = torch.tensor([[1.0, 0], [0, 1.0]])
    b = torch.tensor([[1.0, 0], [0, -1.0]])
    # Same first token, opposite second token: mean over tokens is 0.
    assert d.token_cosine(torch.stack([a, b]))["mean"] == pytest.approx(0.0)
    assert d.token_cosine(torch.stack([a, a]))["mean"] == pytest.approx(1.0)


def test_derangement_has_no_fixed_point_and_is_seeded() -> None:
    perm = d.derangement(32, seed=0)
    assert sorted(perm) == list(range(32))
    assert all(i != j for i, j in enumerate(perm))
    assert perm == d.derangement(32, seed=0)
    assert perm != d.derangement(32, seed=1)


def test_grad_norms_per_parameter_and_frozen_check() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 1))
    model[1].requires_grad_(False)
    model(torch.ones(1, 3)).sum().backward()
    norms = d.grad_norms(model)
    assert set(norms) == {"0.weight", "0.bias"}
    assert all(v > 0 for v in norms.values())
    assert not d.any_grad(model[1])
    assert d.any_grad(model)


SUMMARY = {
    "cosine": {"photos": {"raw": {"mean": 0.6}}, "colours": {"raw": {"min": 0.5}}},
    "loss_after": {
        "correct": 0.01,
        "swapped": 2.0,
        "white": 1.5,
        "black": 1.8,
        "noise": 3.0,
        "zero": 2.5,
    },
    "grads": {"init": {"fc1.weight": 0.3}, "after": {"fc1.weight": 0.001}},
    "frozen_have_grads": False,
}


def _with(**changes) -> dict:
    summary = {k: (dict(v) if isinstance(v, dict) else v) for k, v in SUMMARY.items()}
    for key, value in changes.items():
        summary[key] = value
    return summary


def test_reading_of_a_healthy_summary() -> None:
    assert d.reading(SUMMARY) == {
        "feature_bug": False,
        "colour_lost_in_tower": False,
        "image_used_by_overfit": True,
        "gradient_bug": False,
    }


def test_reading_flags_each_problem() -> None:
    near_same = {"photos": {"raw": {"mean": 0.995}}, "colours": {"raw": {"min": 0.999}}}
    flags = d.reading(_with(cosine=near_same))
    assert flags["feature_bug"] and flags["colour_lost_in_tower"]
    weak = dict(SUMMARY["loss_after"], swapped=0.03)
    assert not d.reading(_with(loss_after=weak))["image_used_by_overfit"]
    dead = {"init": {"fc1.weight": 0.0}, "after": {"fc1.weight": math.nan}}
    assert d.reading(_with(grads=dead))["gradient_bug"]
    assert d.reading(_with(frozen_have_grads=True))["gradient_bug"]
