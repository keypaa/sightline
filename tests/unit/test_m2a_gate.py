"""The frozen grounding gate and its summaries (sightline.m2a.gate)."""

from __future__ import annotations

import pytest

from sightline.m2a.claims import (
    Claim,
    ClaimResult,
    Verdict,
)
from sightline.m2a.gate import (
    CONTRADICTION_CEILING,
    HUMAN_AGREEMENT_FLOOR,
    PLANTED_REJECTION_FLOOR,
    summarise,
    summarise_blind,
    summarise_planted,
    wilson_upper,
)


def test_summary_reports_rate_and_upper_bound():
    results = [
        ClaimResult(
            Claim(0, 1, "q", "a", "c", "colour"),
            verdicts=[Verdict("v1", "false")],
        )
    ] + [
        ClaimResult(Claim(i, 1, "q", "a", "c", "colour"), verdicts=[Verdict("v1", "true")])
        for i in range(1, 10)
    ]

    summary = summarise(results)

    assert summary["n_claims"] == 10
    assert summary["contradicted"] == 1
    assert summary["contradiction_rate"] == pytest.approx(0.1)
    assert summary["contradiction_rate_upper_95"] is not None
    assert summary["contradiction_rate_upper_95"] > summary["contradiction_rate"]


def test_summary_breaks_down_by_claim_type():
    results = [
        ClaimResult(Claim(0, 1, "q", "a", "c", "count"), verdicts=[Verdict("v1", "true")]),
        ClaimResult(Claim(1, 1, "q", "a", "c", "colour"), verdicts=[Verdict("v1", "false")]),
    ]

    summary = summarise(results)

    assert summary["by_type"]["count"]["n"] == 1
    assert summary["by_type"]["colour"]["contradicted"] == 1


def test_planted_rejection_is_measured_against_the_frozen_floor():
    caught = [
        ClaimResult(Claim(i, 1, "q", "a", "c", "colour"), verdicts=[Verdict("v1", "false")])
        for i in range(9)
    ]
    missed = [ClaimResult(Claim(99, 1, "q", "a", "c", "colour"), verdicts=[Verdict("v1", "true")])]

    summary = summarise_planted(caught + missed)

    assert summary["n_planted"] == 10
    assert summary["rejection_rate"] == pytest.approx(0.9)
    assert summary["passes"] is True
    assert summary["floor"] == PLANTED_REJECTION_FLOOR


def test_frozen_thresholds_have_their_decided_values():
    assert CONTRADICTION_CEILING == 0.15
    assert PLANTED_REJECTION_FLOOR == 0.90
    assert HUMAN_AGREEMENT_FLOOR == 0.85


def test_blind_summary_reports_a_rate_and_warns_it_is_unthresholded():
    rows = [
        {"blind_answer": "red", "blind_matches": True},
        {"blind_answer": "blue", "blind_matches": False},
    ]

    summary = summarise_blind(rows)

    assert summary["n_questions"] == 2
    assert summary["blind_rate"] == pytest.approx(0.5)
    assert "[U]" in summary["note"]


def test_wilson_upper_is_wider_than_the_point_estimate():
    upper = wilson_upper(45, 50)

    assert upper is not None
    assert upper > 0.9
    assert upper < 1.0


def test_an_error_row_is_never_counted_as_cant_tell():
    from sightline.m2a.claims import ClaimResult, Verdict
    from sightline.m2a.gate import summarise

    results = [
        ClaimResult(
            Claim(0, 1, "q", "a", "c", "colour", claim_id="x"),
            verdicts=[Verdict("v1", "can't-tell", error="429")],
        )
    ]
    summary = summarise(results)
    assert summary["n_errored"] == 1
    assert summary["n_judged"] == 0
    assert summary["contradiction_rate"] is None


def _image_results(contradicted_images: int, clean_images: int, per_image: int) -> list:
    """Whole images contradicted or clean: the within-image correlation the bootstrap respects."""

    rows = []
    for image in range(contradicted_images + clean_images):
        verdict = "false" if image < contradicted_images else "true"
        for turn in range(per_image):
            claim = Claim(image, turn, "q", "a", "c", "colour")
            rows.append(ClaimResult(claim, verdicts=[Verdict("v1", verdict)]))
    return rows


def test_the_gate_bound_is_a_cluster_bootstrap_by_image():
    """0049 item 9: claims within an image are correlated, so per-claim Wilson is too narrow."""

    from sightline.m2a.gate import cluster_bootstrap_upper

    results = _image_results(contradicted_images=5, clean_images=45, per_image=6)
    summary = summarise(results)

    assert summary["contradiction_rate"] == pytest.approx(0.1)
    wilson = wilson_upper(30, 300)
    assert summary["contradiction_rate_wilson_upper_95"] == pytest.approx(wilson)
    assert summary["contradiction_rate_upper_95"] > wilson
    assert summary["contradiction_rate_upper_95"] == cluster_bootstrap_upper(results)
    assert summary["bootstrap"] == {"by": "image", "resamples": 10_000, "seed": 0}


def test_the_cluster_bootstrap_is_deterministic_for_a_seed():
    from sightline.m2a.gate import cluster_bootstrap_upper

    results = _image_results(contradicted_images=3, clean_images=17, per_image=3)
    assert cluster_bootstrap_upper(results, seed=0) == cluster_bootstrap_upper(results, seed=0)
    assert cluster_bootstrap_upper([]) is None
