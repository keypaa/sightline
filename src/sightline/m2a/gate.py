"""The frozen M2a grounding gate (DECISIONS/0049 item 9) and its summaries.

Contradicted rate: the upper end of a 95% cluster bootstrap by image must stay at
or below the ceiling. Planted errors: the rejection rate must reach the floor.
Human review: the owner must agree with the verifiers often enough.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sightline.m2a.claims import VERDICT_UNSURE, ClaimResult

# The contradiction-rate bound resamples images, not claims (0049 item 9).
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

# Frozen in DECISIONS 0049 before the pilot run.
CONTRADICTION_CEILING = 0.15
PLANTED_REJECTION_FLOOR = 0.90
HUMAN_AGREEMENT_FLOOR = 0.85

# The review page's two decisions (tools/m2a_review_template.html). One vocabulary,
# so the page and the gate cannot drift apart again.
REVIEW_RIGHT = "right"
REVIEW_WRONG = "wrong"


def human_agreement(decisions: list[dict[str, Any]]) -> float | None:
    """Share of reviewed claims where the owner judged the verifiers right."""

    if not decisions:
        return None
    return sum(1 for d in decisions if d.get("decision") == REVIEW_RIGHT) / len(decisions)


def stratified_agreement(
    decisions: list[dict[str, Any]], strata: dict[str, str | None], weights: dict[str, float]
) -> float | None:
    """Human agreement weighted by each stratum's share of the gate sample (DECISIONS/0081).

    The review oversamples verifier disagreement on purpose, so the raw share of
    right calls understates agreement on the sample the gate measured. Strata with
    no reviewed claim are left out and the remaining weights renormalised.
    """

    calls: dict[str, list[bool]] = {}
    for d in decisions:
        stratum = strata.get(d.get("claim_id"))
        if stratum in weights:
            calls.setdefault(stratum, []).append(d.get("decision") == REVIEW_RIGHT)
    total = sum(weights[s] for s in calls)
    if not total:
        return None
    return sum(weights[s] * sum(c) / len(c) for s, c in calls.items()) / total


def summarise(results: list[ClaimResult]) -> dict[str, Any]:
    """Report contradiction, can't-tell and per-type rates, with the gate's upper bound.

    The gate compares the cluster-bootstrap bound with the ceiling; the per-claim
    Wilson bound is reported beside it for context only.

    A call that failed is a gap, not a "can't-tell": counting errors as unsure would
    turn a rate limit into an apparently cautious model.
    """

    n = len(results)
    judged = [r for r in results if r.verdicts and all(not v.error for v in r.verdicts)]
    errored = n - len(judged)
    contradicted = sum(1 for r in judged if r.contradicted)
    unsure = sum(1 for r in judged if all(v.verdict == VERDICT_UNSURE for v in r.verdicts))

    by_type: dict[str, dict[str, int]] = {}
    for result in judged:
        bucket = by_type.setdefault(
            result.claim.claim_type, {"n": 0, "contradicted": 0, "unsure": 0}
        )
        bucket["n"] += 1
        bucket["contradicted"] += int(result.contradicted)
        bucket["unsure"] += int(all(v.verdict == VERDICT_UNSURE for v in result.verdicts))

    n_judged = len(judged)
    return {
        "n_claims": n,
        "n_judged": n_judged,
        "n_errored": errored,
        "contradicted": contradicted,
        "contradiction_rate": (contradicted / n_judged) if n_judged else None,
        "contradiction_rate_upper_95": cluster_bootstrap_upper(judged),
        "contradiction_rate_wilson_upper_95": wilson_upper(contradicted, n_judged),
        "bootstrap": {"by": "image", "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "can_tell_share": (unsure / n_judged) if n_judged else None,
        "by_type": dict(sorted(by_type.items())),
        "thresholds": {
            "contradiction_ceiling": CONTRADICTION_CEILING,
            "planted_rejection_floor": PLANTED_REJECTION_FLOOR,
            "human_agreement_floor": HUMAN_AGREEMENT_FLOOR,
        },
    }


def cluster_bootstrap_upper(
    results: list[ClaimResult], *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> float | None:
    """Upper end of a 95% cluster bootstrap of the contradiction rate, resampling images.

    Claims from one image share its difficulty, so they are not independent draws;
    resampling whole images keeps that correlation in the interval.
    """

    per_image: dict[Any, list[int]] = {}
    for result in results:
        counts = per_image.setdefault(result.claim.image_id, [0, 0])
        counts[0] += int(result.contradicted)
        counts[1] += 1
    if not per_image:
        return None
    contradicted, claims = (np.array(column) for column in zip(*per_image.values(), strict=True))
    picks = np.random.default_rng(seed).integers(0, len(claims), size=(resamples, len(claims)))
    rates = contradicted[picks].sum(axis=1) / claims[picks].sum(axis=1)
    return float(np.quantile(rates, 0.975))


def wilson_upper(successes: int, n: int, z: float = 1.959964) -> float | None:
    """Upper bound of the Wilson interval, for a frozen ceiling comparison."""

    if n <= 0:
        return None
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    margin = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denominator
    return centre + margin


def summarise_planted(results: list[ClaimResult]) -> dict[str, Any]:
    """Rejection rate on planted errors — the guard against an acquiescent verifier.

    A call that failed is a gap, not a miss: including it would let a quota failure
    flip the gate. This mirrors the rule used for real claims.
    """

    results = [r for r in results if r.verdicts and all(not v.error for v in r.verdicts)]
    n = len(results)
    caught = sum(1 for r in results if r.contradicted)
    return {
        "n_planted": n,
        "rejected": caught,
        "rejection_rate": (caught / n) if n else None,
        "floor": PLANTED_REJECTION_FLOOR,
        "passes": (caught / n) >= PLANTED_REJECTION_FLOOR if n else False,
    }


def summarise_blind(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How often a text-only model reproduces the answer without the image."""

    scored = [r for r in rows if r.get("blind_answer") is not None]
    hits = sum(1 for r in scored if r.get("blind_matches"))
    return {
        "n_questions": len(scored),
        "blind_reproduced": hits,
        "blind_rate": (hits / len(scored)) if scored else None,
        "note": (
            "A high rate means the question is answerable without the image and "
            "teaches the projector nothing visual. Threshold is [U] until the "
            "distribution is seen (DECISIONS 0049)."
        ),
    }


def gate_summary(results: list[ClaimResult], blind_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The whole gate over real and planted claims, plus the blind summary."""

    summary = summarise([r for r in results if not r.claim.planted])
    summary["planted"] = summarise_planted([r for r in results if r.claim.planted])
    summary["blind"] = summarise_blind(blind_rows)
    upper = summary["contradiction_rate_upper_95"]
    summary["passes_contradiction"] = upper is not None and upper <= CONTRADICTION_CEILING
    summary["passes_planted"] = summary["planted"]["passes"]
    return summary
