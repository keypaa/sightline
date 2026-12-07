"""The verify CLI end to end: extract, plant, judge, blind, report."""

from __future__ import annotations

import json


def test_report_reads_flat_verdict_rows(monkeypatch, tmp_path):
    """judge writes flat rows; report must read the same shape it writes."""

    import sightline.m2a.verify as verify

    claims = tmp_path / "claims.jsonl"
    claims.write_text(
        json.dumps(
            {
                "claim_id": "a",
                "image_id": 1,
                "turn": 1,
                "claim": "Red (car)",
                "claim_type": "colour",
                "answer": "Red.",
                "question": "q",
            }
        )
        + "\n"
    )
    verdicts = tmp_path / "verdicts.jsonl"
    verdicts.write_text(
        json.dumps(
            {
                "claim_id": "a",
                "image_id": 1,
                "verifier_model": "v",
                "verdict": "false",
                "evidence": "no",
                "error": None,
            }
        )
        + "\n"
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "verify",
            "report",
            "--verdicts",
            str(verdicts),
            "--blind",
            str(tmp_path / "none.jsonl"),
            "--out",
            str(tmp_path / "s.json"),
        ],
    )
    assert verify.main() == 1
    summary = json.loads((tmp_path / "s.json").read_text())
    assert summary["n_claims"] == 1
    assert summary["contradiction_rate"] == 1.0


def test_judge_writes_a_row_for_a_failed_call(monkeypatch, tmp_path):
    """A rate limit must be persisted as an error row, not swallowed."""

    import sightline.m2a.verify as verify
    from sightline.m2a.transport import RateLimited

    claims = tmp_path / "claims.jsonl"
    claims.write_text(
        json.dumps(
            {
                "claim_id": "a",
                "image_id": 1,
                "turn": 1,
                "claim": "Red (car)",
                "claim_type": "colour",
                "answer": "Red.",
                "question": "q",
                "image_path": None,
            }
        )
        + "\n"
    )

    class Boom:
        def __init__(self, model: str) -> None:
            self.model = model

        def __call__(self, image, prompt):
            raise RateLimited(status=429, message="Rate limit exceeded")

    import sightline.m2a.transport as vt

    monkeypatch.setattr(vt, "CliCaller", lambda model, timeout=300: Boom(model))
    monkeypatch.setattr(
        "sys.argv",
        [
            "verify",
            "judge",
            "--claims",
            str(claims),
            "--out",
            str(tmp_path / "v.jsonl"),
            "--workers",
            "1",
        ],
    )
    verify.main()

    lines = (tmp_path / "v.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    assert len(rows) == len(verify.VERIFIERS)  # one error row per verifier
    assert rows[0]["error"]


def test_a_retry_can_heal_a_previous_error_row(monkeypatch, tmp_path):
    """An error row from a 429 must not poison the claim forever."""

    import sightline.m2a.verify as verify

    claims = tmp_path / "claims.jsonl"
    claims.write_text(
        json.dumps(
            {
                "claim_id": "a",
                "image_id": 1,
                "turn": 1,
                "claim": "Red (car)",
                "claim_type": "colour",
                "answer": "Red.",
                "question": "q",
                "image_path": None,
            }
        )
        + "\n"
    )
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text(
        json.dumps(
            {
                "claim_id": "a",
                "image_id": 1,
                "verifier_model": "v",
                "verdict": "can't-tell",
                "error": "429",
                "planted": False,
            }
        )
        + "\n"
    )

    class Good:
        model = "v"

        def __call__(self, image, prompt):
            return "true\nbecause"

    import sightline.m2a.transport as vt

    monkeypatch.setattr(vt, "CliCaller", lambda model, timeout=300: Good())
    monkeypatch.setattr(
        "sys.argv",
        [
            "verify",
            "judge",
            "--claims",
            str(claims),
            "--models",
            "v",
            "--out",
            str(verdicts),
            "--workers",
            "1",
        ],
    )
    verify.main()

    rows = [json.loads(line) for line in verdicts.read_text().splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["verdict"] == "true"
    assert rows[0]["error"] is None


def test_a_stoped_judge_run_exits_nonzero(monkeypatch, tmp_path):
    """An early quota stop must not look like a successful complete run."""

    import sightline.m2a.transport as vt
    import sightline.m2a.verify as verify
    from sightline.m2a.transport import RateLimited

    claims = tmp_path / "claims.jsonl"
    lines = [
        {
            "claim_id": f"c{i}",
            "image_id": i,
            "turn": 1,
            "claim": "c",
            "claim_type": "colour",
            "answer": "a",
            "question": "q",
            "image_path": None,
        }
        for i in range(3)
    ]
    claims.write_text("\n".join(json.dumps(r) for r in lines) + "\n")

    class Boom:
        model = "v"

        def __call__(self, image, prompt):
            raise RateLimited(status=429, message="Rate limit exceeded")

    monkeypatch.setattr(vt, "CliCaller", lambda model, timeout=300: Boom())
    monkeypatch.setattr(
        "sys.argv",
        [
            "verify",
            "judge",
            "--claims",
            str(claims),
            "--models",
            "v",
            "--out",
            str(tmp_path / "v.jsonl"),
            "--workers",
            "1",
        ],
    )

    assert verify.main() == 1
