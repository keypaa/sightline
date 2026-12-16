"""Tests for the calibration review tool."""

from __future__ import annotations

import json
from pathlib import Path

from tools.m2a_review import _verdict_rows, render, stratify


def result(
    image_id: int, claim: str, verdicts: list[str], claim_type: str = "colour"
) -> list[dict]:
    """Flat verdict rows, the shape judge actually writes."""

    return [
        {
            "claim_id": f"c{image_id}",
            "image_id": image_id,
            "turn": 1,
            "claim": claim,
            "claim_type": claim_type,
            "planted": False,
            "verifier_model": "a/b",
            "verdict": v,
            "evidence": f"evidence for {v}",
            "error": None,
            "image_path": None,
        }
        for v in verdicts
    ]


def test_verdict_rows_flatten_results():
    rows = _verdict_rows(result(1, "Red (car)", ["true", "false"]))

    assert len(rows) == 1
    assert rows[0]["claim"] == "Red (car)"
    assert len(rows[0]["verdicts"]) == 2


def test_stratify_over_samples_disagreement():
    flat = [r for i in range(10) for r in result(i, f"claim {i}", ["true", "false"])]
    flat += [r for i in range(90) for r in result(100 + i, f"claim {i}", ["true", "true"])]
    rows = _verdict_rows(flat)

    picked = stratify(rows, sample=20, seed=0)

    assert len(picked) == 20
    assert sum(1 for r in picked if len({v["verdict"] for v in r["verdicts"]}) > 1) == 10


def test_stratify_returns_everything_when_sample_exceeds_population():
    rows = _verdict_rows(result(0, "a", ["true"]))

    assert stratify(rows, sample=50, seed=0) == rows


def test_render_names_every_claim_and_skips_a_missing_image(tmp_path: Path):
    rows = _verdict_rows(result(1, "Red (car)", ["false"]))
    out = tmp_path / "review.html"

    render(rows, out, tmp_path, "Test review")

    html = out.read_text()
    assert "Red (car)" in html
    assert "image not found" in html
    assert "Test review" in html


def test_render_emits_an_absolute_file_uri_for_an_existing_image(tmp_path: Path):
    image = tmp_path / "000000000001.jpg"
    image.write_bytes(b"x")
    rows = _verdict_rows(
        [{**r, "image_path": str(image)} for r in result(1, "Red (car)", ["true"])]
    )
    out = tmp_path / "review.html"

    render(rows, out, tmp_path, "Test review")

    assert 'src="file:///' in out.read_text()


def test_render_marks_a_planted_claim(tmp_path: Path):
    rows = _verdict_rows([{**r, "planted": True} for r in result(1, "Blue (car)", ["false"])])
    out = tmp_path / "review.html"

    render(rows, out, tmp_path, "Test review")

    assert "tag-planted" in out.read_text()


def test_cards_are_inside_main(tmp_path: Path):
    """Cards appended after </main> lose the page padding and clip at the edge."""

    rows = _verdict_rows(result(1, "Red (car)", ["true"]))
    out = tmp_path / "review.html"

    render(rows, out, tmp_path, "Test review")

    html = out.read_text()
    main_start = html.index("<main>")
    main_end = html.index("</main>")
    card_at = html.index('<article class="card"')
    assert main_start < card_at < main_end


def test_merge_writes_one_row_per_decision(tmp_path: Path):
    from tools.m2a_review import merge_decisions

    export = {"decisions": [{"image_id": 1, "turn": 1, "decision": "right"}]}
    added, rejected = merge_decisions(
        export,
        tmp_path / "d.jsonl",
        reviewer="k",
        reviewed_at="2026-11-21T00:00:00+00:00",
    )
    assert (added, rejected) == (1, 0)


def test_merge_rejects_a_decision_with_no_matching_claim(tmp_path: Path):
    from tools.m2a_review import merge_decisions

    claims = tmp_path / "claims.jsonl"
    claims.write_text(json.dumps({"claim_id": "abc", "image_id": 1, "turn": 1}) + "\n")
    export = {"decisions": [{"image_id": 2, "turn": 9, "decision": "right"}]}
    added, rejected = merge_decisions(
        export,
        tmp_path / "d.jsonl",
        reviewer="k",
        reviewed_at="2026-11-21T00:00:00+00:00",
        claims_path=claims,
    )
    assert (added, rejected) == (0, 1)


def test_merge_prefers_a_claim_id_from_the_export(tmp_path: Path):
    """The page can carry claim_id directly; (image_id, turn) is the legacy fallback."""

    from tools.m2a_review import merge_decisions

    export = {"decisions": [{"claim_id": "abc", "image_id": 99, "turn": 9, "decision": "right"}]}
    out = tmp_path / "d.jsonl"
    added, rejected = merge_decisions(
        export, out, reviewer="k", reviewed_at="2026-11-21T00:00:00+00:00"
    )
    assert (added, rejected) == (1, 0)
    row = json.loads(out.read_text().splitlines()[0])
    assert row["claim_id"] == "abc"


def test_review_main_runs_without_a_conflicting_flag(tmp_path: Path, monkeypatch):
    """The tool crashed at parser construction: --out was registered twice."""

    import sys

    from tools import m2a_review

    results = tmp_path / "results.jsonl"
    # The real file is flat: one verdict row per claim per verifier.
    results.write_text(
        json.dumps(
            {
                "claim_id": "abc",
                "image_id": 1,
                "turn": 1,
                "claim": "Red (car)",
                "claim_type": "colour",
                "planted": False,
                "verifier_model": "v",
                "verdict": "true",
                "evidence": "yes",
                "error": None,
                "image_path": None,
            }
        )
        + "\n"
    )
    out = tmp_path / "review.html"

    monkeypatch.setattr(
        sys,
        "argv",
        ["m2a_review.py", "--verdicts", str(results), "--out", str(out), "--sample", "5"],
    )
    assert m2a_review.main() == 0
    assert out.exists()


def test_verdict_rows_carry_turn_and_claim_id():
    from tools.m2a_review import _verdict_rows

    rows = _verdict_rows(
        [
            {
                "claim_id": "abc",
                "image_id": 1,
                "turn": 2,
                "claim": "c",
                "claim_type": "colour",
                "planted": False,
                "verifier_model": "v",
                "verdict": "can't-tell",
                "evidence": "",
                "error": None,
                "image_path": None,
            }
        ]
    )

    assert rows[0]["turn"] == 2
    assert rows[0]["claim_id"] == "abc"


def test_render_page_carries_the_claim_id(tmp_path: Path):
    from tools.m2a_review import _verdict_rows, render

    rows = _verdict_rows(
        [
            {
                "claim_id": "abc",
                "image_id": 1,
                "turn": 2,
                "claim": "Red (car)",
                "claim_type": "colour",
                "planted": False,
                "verifier_model": "v",
                "verdict": "true",
                "evidence": "yes",
                "error": None,
                "image_path": None,
            }
        ]
    )
    out = tmp_path / "r.html"

    render(rows, out, tmp_path, "test")

    html = out.read_text()
    assert 'data-claim-id="abc"' in html
    assert 'data-turn="2"' in html


def test_the_page_exports_the_vocabulary_the_gate_counts():
    """The page wrote "right" while the gate counted "verifiers_right": agreement was 0."""

    from sightline.m2a.gate import REVIEW_RIGHT, REVIEW_WRONG, human_agreement

    template = (Path(__file__).parents[2] / "tools/m2a_review_template.html").read_text()
    assert f'"{REVIEW_RIGHT}" : "{REVIEW_WRONG}"' in template
    decisions = [{"decision": REVIEW_RIGHT}, {"decision": REVIEW_RIGHT}, {"decision": REVIEW_WRONG}]
    assert human_agreement(decisions) == 2 / 3
    assert human_agreement([]) is None


def test_a_changed_decision_counts_once(tmp_path: Path):
    from tools.m2a_review import merge_decisions

    out = tmp_path / "d.jsonl"
    for decision in ("right", "wrong"):
        export = {
            "decisions": [{"claim_id": "abc", "image_id": 1, "turn": 1, "decision": decision}]
        }
        merge_decisions(export, out, reviewer="k", reviewed_at="t")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["claim_id"], r["decision"]) for r in rows] == [("abc", "wrong")]


def test_remerging_the_same_export_adds_nothing(tmp_path: Path):
    from tools.m2a_review import merge_decisions

    out = tmp_path / "d.jsonl"
    export = {"decisions": [{"claim_id": "abc", "image_id": 1, "turn": 1, "decision": "right"}]}
    assert merge_decisions(export, out, reviewer="k", reviewed_at="t") == (1, 0)
    assert merge_decisions(export, out, reviewer="k", reviewed_at="t") == (0, 0)


def test_a_planted_and_a_real_claim_on_one_turn_stay_apart(tmp_path: Path):
    """Real and planted claims share (image_id, turn); the page must key on claim_id."""

    from tools.m2a_review import merge_decisions

    rows = _verdict_rows(
        result(1, "Red (car)", ["true"])
        + [{**r, "claim_id": "p1", "planted": True} for r in result(1, "Blue (car)", ["false"])]
    )
    out = tmp_path / "review.html"
    render(rows, out, tmp_path, "Test review")
    html = out.read_text()
    assert 'data-claim-id="c1"' in html and 'data-claim-id="p1"' in html
    template = (Path(__file__).parents[2] / "tools/m2a_review_template.html").read_text()
    assert "dataset.claimId" in template and "dataset.id}:${card.dataset.turn" not in template

    export = {
        "decisions": [
            {"claim_id": "c1", "image_id": 1, "turn": 1, "decision": "right"},
            {"claim_id": "p1", "image_id": 1, "turn": 1, "decision": "wrong"},
        ]
    }
    decisions = tmp_path / "d.jsonl"
    assert merge_decisions(export, decisions, reviewer="k", reviewed_at="t") == (2, 0)


def test_strata_follow_0049_disagreement_and_both_agreements():
    rows = _verdict_rows(
        result(1, "a", ["true", "false"])
        + result(2, "b", ["true", "true"])
        + result(3, "c", ["false", "false"])
        + result(4, "d", ["can't-tell", "can't-tell"])
    )
    picked = {r["claim_id"] for r in stratify(rows, 3, seed=0)}
    assert picked == {"c1", "c2", "c3"}


def test_a_card_shows_the_gate_verdict_and_asks_about_it(tmp_path: Path):
    """DECISIONS/0081: a click judges the gate's verdict, false if either verifier says false."""

    rows = _verdict_rows(result(1, "Two (dogs)", ["true", "false"]) + result(2, "Red", ["true"]))
    out = tmp_path / "review.html"
    render(rows, out, tmp_path, "t")
    html = out.read_text()
    assert html.count("Gate right") == 2 and html.count("Gate wrong") == 2
    first, second = html.split('data-claim-id="c2"')[0], html.split('data-claim-id="c2"')[1]
    assert "Gate verdict: <strong>false</strong>" in first
    assert "Gate verdict: <strong>true</strong>" in second


def test_stratified_agreement_weights_each_stratum_by_its_share():
    from sightline.m2a.gate import REVIEW_RIGHT, REVIEW_WRONG, stratified_agreement

    decisions = [
        {"claim_id": "a", "decision": REVIEW_RIGHT},
        {"claim_id": "b", "decision": REVIEW_WRONG},
        {"claim_id": "c", "decision": REVIEW_RIGHT},
    ]
    strata = {"a": "disagree", "b": "disagree", "c": "agree_true"}
    # disagree is half right and 10% of claims; agree_true is all right and 90%.
    weights = {"disagree": 0.1, "agree_true": 0.9, "agree_false": 0.5}
    # agree_false has no reviewed item: left out, the rest renormalised over 1.0.
    assert abs(stratified_agreement(decisions, strata, weights) - (0.1 * 0.5 + 0.9) / 1.0) < 1e-12
    assert stratified_agreement([], strata, weights) is None


def test_a_row_id_is_never_read_as_a_coco_file_name(tmp_path: Path):
    """image_id is the corpus row id: 000000000001.jpg would be some other photo."""

    (tmp_path / "000000000001.jpg").write_bytes(b"x")
    out = tmp_path / "review.html"
    render(_verdict_rows(result(1, "Red (car)", ["true"])), out, tmp_path, "t")
    assert "image not found" in out.read_text()


def test_image_paths_come_from_the_claims_file(tmp_path: Path):
    from tools.m2a_review import fill_image_paths

    claims = tmp_path / "claims.jsonl"
    claims.write_text(json.dumps({"claim_id": "c1", "image_path": "a/000000506045.jpg"}) + "\n")
    rows = fill_image_paths(_verdict_rows(result(1, "Red (car)", ["true"])), claims)
    assert rows[0]["path"] == "a/000000506045.jpg"
