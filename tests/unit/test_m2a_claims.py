"""Claim extraction, classification and planted errors (sightline.m2a.claims)."""

from __future__ import annotations

from pathlib import Path

from sightline.m2a.claims import (
    CLAIM_TYPES,
    Claim,
    ClaimResult,
    Verdict,
    classify_claim,
    extract_claims,
    plant_errors,
)
from sightline.m2a.ids import claim_id


def conversation(turns: list[tuple[str, str]], image_id: int = 0) -> dict:
    messages: list[dict] = []
    for question, answer in turns:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer})
    return {"id": image_id, "messages": messages}


def test_extract_one_claim_per_qa_turn():
    rows = [
        conversation(
            [
                ("What colour is the car?", "Red."),
                ("How many cars are there?", "Three."),
            ]
        )
    ]

    claims = extract_claims(rows)

    assert len(claims) == 2
    assert claims[0].claim_type == "colour"
    assert claims[1].claim_type == "count"


def test_extract_skips_a_turn_without_an_answer():
    rows = [{"id": 0, "messages": [{"role": "user", "content": "What colour?"}]}]

    assert extract_claims(rows) == []


def test_claim_names_its_referent():
    rows = [conversation([("What colour is the red motorbike?", "Red.")])]

    claim = extract_claims(rows)[0]

    # The answer is kept verbatim and the referent appended, so a verifier checks
    # the claim without guessing which object is meant.
    assert "red motorbike" in claim.claim.lower()
    assert claim.claim.startswith("Red")
    assert claim.claim.endswith("(red motorbike)")


def test_classify_covers_every_documented_type():
    for question, answer, expected in [
        ("Is there a dog?", "Yes.", "existence"),
        ("How many people?", "Two.", "count"),
        ("What colour is it?", "Blue.", "colour"),
        ("Where is the cat?", "Left.", "spatial"),
        ("What does the sign say?", "Stop.", "text"),
        ("What is the man doing?", "Running.", "action"),
    ]:
        assert classify_claim(question, answer) == expected


def test_classify_returns_only_documented_types():
    for question, answer in [("What is this?", "A thing."), ("Describe it.", "A scene.")]:
        assert classify_claim(question, answer) in CLAIM_TYPES


def test_planted_errors_alter_the_claim_and_record_the_original():
    claims = [Claim(0, 1, "What colour is it?", "Red.", "Red (car)", "colour")]

    planted = plant_errors(claims, seed=0)

    assert planted
    assert planted[0].planted is True
    assert planted[0].original == "Red (car)"
    assert planted[0].claim != "Red (car)"


def test_planted_errors_are_reproducible():
    claims = [
        Claim(0, 1, "What colour is it?", "Red.", "Red (car)", "colour"),
        Claim(1, 1, "How many?", "Three.", "Three (dogs)", "count"),
    ]

    assert plant_errors(claims, seed=0) == plant_errors(claims, seed=0)


def test_contradiction_requires_a_false_verdict():
    claim = Claim(0, 1, "q", "a", "Red (car)", "colour")
    result = ClaimResult(
        claim=claim,
        verdicts=[Verdict("v1", "true"), Verdict("v2", "false")],
    )

    assert result.contradicted is True
    assert result.all_sure is True


def test_a_verifier_error_is_not_a_contradiction():
    claim = Claim(0, 1, "q", "a", "Red (car)", "colour")
    result = ClaimResult(claim=claim, verdicts=[Verdict("v1", "false", error="timeout")])

    assert result.contradicted is False
    assert result.all_sure is False


def test_cant_tell_is_not_a_contradiction():
    claim = Claim(0, 1, "q", "a", "Red (car)", "colour")
    result = ClaimResult(claim=claim, verdicts=[Verdict("v1", "can't-tell")])

    assert result.contradicted is False


def test_count_referent_is_the_thing_counted_not_the_sentence_tail():
    from sightline.m2a.claims import make_declarative

    assert make_declarative("How many tiers does the cake have?", "Five.") == (
        "Five (tiers of the cake)"
    )
    # The preposition from the question is kept, so the referent reads naturally.
    assert make_declarative("How many wheels are visible on the skateboard?", "Four.") == (
        "Four (wheels on the skateboard)"
    )
    assert make_declarative("How many people are there?", "Two.") == "Two (people)"


def test_colour_referent_is_unchanged_by_the_count_fix():
    from sightline.m2a.claims import make_declarative

    assert make_declarative("What color is the woman's skirt?", "Red.") == ("Red (woman's skirt)")


def test_claim_id_is_set_and_stable_across_extracts():
    rows = [
        {
            "id": 5,
            "file_name": "a.jpg",
            "messages": [
                {"role": "user", "content": "What colour is the car?"},
                {"role": "assistant", "content": "Red."},
            ],
        }
    ]
    first = extract_claims(rows)
    second = extract_claims(rows)
    assert first[0].claim_id
    assert first[0].claim_id == second[0].claim_id
    assert first[0].claim_id == claim_id(5, 1, "Red (car)")


def test_a_missing_image_does_not_drop_the_claim(tmp_path: Path):
    rows = [
        {
            "id": 5,
            "file_name": "gone.jpg",
            "messages": [
                {"role": "user", "content": "What colour is the car?"},
                {"role": "assistant", "content": "Red."},
            ],
        }
    ]
    claim = extract_claims(rows, images_dir=tmp_path)[0]
    assert claim.image_path is None
    assert claim.claim_id


def test_planted_claims_keep_their_image():
    """A planted claim judged without its image measures nothing."""

    original = Claim(
        image_id=5,
        turn=1,
        question="q",
        answer="Red.",
        claim="Red (car)",
        claim_type="colour",
        claim_id="a",
        image_path="artifacts/m2a_images/5.jpg",
    )
    planted = plant_errors([original], seed=0)[0]

    assert planted.image_path == "artifacts/m2a_images/5.jpg"
    assert planted.claim_id != original.claim_id
