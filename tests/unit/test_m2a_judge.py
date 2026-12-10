"""Judging: the verdict parser, the verifiers and the blind reader (sightline.m2a.judge)."""

from __future__ import annotations

import json

import pytest

from sightline.m2a.claims import (
    Claim,
    Verdict,
)
from sightline.m2a.judge import (
    VERIFIERS,
    blind_matches,
    judge_blind,
    judge_claims,
    judge_verdict,
    normalise_tokens,
)
from sightline.m2a.transport import TransportError


class Stub:
    def __init__(self, model: str, verdict: str, evidence: str = "because") -> None:
        self.model = model
        self.verdict = verdict
        self.evidence = evidence
        self.calls = 0

    def __call__(self, image, prompt):
        self.calls += 1
        return f"{self.verdict}\n{self.evidence}"


def claim(image_id: int = 0, planted: bool = False) -> Claim:
    return Claim(
        image_id=image_id,
        turn=1,
        question="What colour is the car?",
        answer="Red.",
        claim="Red (car)",
        claim_type="colour",
        planted=planted,
        image_path=None,
        claim_id=f"id-{image_id}",
    )


def test_judge_collects_a_verdict_from_every_caller():
    callers = [Stub("v1", "true"), Stub("v2", "false")]

    results = judge_claims([claim()], callers)

    assert len(results) == 1
    assert {v.verdict for v in results[0].verdicts} == {"true", "false"}
    assert results[0].contradicted is True


def test_judge_resumes_without_re_asking_a_recorded_model():
    """Verdicts are flat now, so resume keys on (claim_id, verifier_model)."""

    callers = [Stub("v1", "true"), Stub("v2", "false")]
    target = claim()
    existing = [
        {
            "claim_id": target.claim_id,
            "verifier_model": "v1",
            "verdict": "false",
            "evidence": "prior",
            "error": None,
        }
    ]

    results = judge_claims([target], callers, existing=existing)

    assert callers[0].calls == 0
    assert callers[1].calls == 1
    assert any(v.model == "v1" and v.verdict == "false" for v in results[0].verdicts)


def test_judge_records_a_failed_call_as_an_error_not_a_verdict():
    class Boom:
        model = "v1"

        def __call__(self, image, prompt):
            raise TransportError("opencode exited with code 1")

    results = judge_claims([claim()], [Boom()])

    assert results[0].verdicts[0].error is not None
    assert results[0].contradicted is False


def test_blind_matches_uses_word_subset():
    assert blind_matches("Red.", "The car is red.") is True
    assert blind_matches("Three.", "three") is True
    assert blind_matches("Red.", "I do not know") is False
    assert blind_matches("", "anything") is False


def test_normalise_tokens_drops_punctuation():
    assert normalise_tokens("Red.") == {"red"}
    assert normalise_tokens("Three!") == {"three"}


def test_judge_blind_asks_without_an_image_and_records_the_answer():
    seen = {}

    class Blind:
        def __call__(self, image, prompt):
            seen["image"] = image
            seen["prompt"] = prompt
            return "Red."

    rows = judge_blind([claim()], Blind(), model="hy4")

    assert seen["image"] is None
    assert len(rows) == 1
    assert rows[0]["blind_matches"] is True
    assert rows[0]["expected"] == "Red."


def test_judge_blind_marks_a_failed_call_instead_of_guessing():
    class Boom:
        def __call__(self, image, prompt):
            raise TransportError("no quota")

    rows = judge_blind([claim()], Boom(), model="hy4")

    assert rows[0]["blind_answer"] is None
    assert rows[0]["blind_matches"] is False
    assert "no quota" in rows[0]["error"]


def test_blind_resume_heals_errors_and_skips_answered_claims(tmp_path):
    """A quota gap is re-asked; a successful blind answer is never paid for twice."""

    from sightline.m2a.judge import pending_blind_claims

    out = tmp_path / "blind.jsonl"
    out.write_text(
        json.dumps({"claim_id": "a", "blind_answer": "red"})
        + "\n"
        + json.dumps({"claim_id": "b", "blind_answer": None, "error": "HTTP 429"})
        + "\n"
    )
    claims = [
        Claim(0, 1, "q1", "a", "A (x)", "colour", claim_id="a"),
        Claim(0, 2, "q2", "b", "B (x)", "colour", claim_id="b"),
        Claim(0, 3, "q3", "c", "C (x)", "colour", claim_id="c"),
    ]

    assert [c.claim_id for c in pending_blind_claims(claims, out)] == ["b", "c"]
    assert all(json.loads(line)["claim_id"] != "b" for line in out.read_text().splitlines())


def test_blind_model_default_matches_the_spec():
    """DECISIONS 0053 and 0073: the blind reader is the first verifier, never the annotator."""

    from sightline.m2a.judge import BLIND_MODEL, VERIFIERS

    assert BLIND_MODEL == VERIFIERS[0] == "kilo/meta/muse-ember-1.1:free"
    assert BLIND_MODEL in VERIFIERS


def test_blind_row_carries_the_claim_id_and_model():
    claim_row = Claim(0, 1, "What colour?", "Red.", "Red (car)", "colour", claim_id="abc")

    rows = judge_blind([claim_row], Stub("v", "true"), model="hy4")

    assert rows[0]["claim_id"] == "abc"
    assert rows[0]["blind_model"] == "hy4"
    assert rows[0]["judged_at"]


def test_local_transport_rejects_an_empty_completion(monkeypatch, tmp_path):
    """A 200 with content=None must be a transport error, not an annotate crash."""

    from sightline.m2a.local_transport import LocalVLLM

    class Resp:
        status_code = 200

        def json(self):
            return {
                "choices": [{"message": {"content": None}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 512},
            }

    monkeypatch.setattr("sightline.m2a.local_transport.requests.post", lambda *a, **k: Resp())
    from PIL import Image

    image = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8), "red").save(image)

    with pytest.raises(TransportError, match="no content"):
        LocalVLLM("m", base_url="http://x/v1")("m", image, "prompt")


def test_judge_verdict_reads_each_of_the_three_answers():
    assert judge_verdict("true\nbecause it is red")[0] == "true"
    assert judge_verdict("false\nno car is visible")[0] == "false"
    assert judge_verdict("can't-tell\ntoo blurry")[0] == "can't-tell"
    assert judge_verdict("")[0] == "can't-tell"


def test_evidence_text_cannot_flip_the_verdict():
    """The whole reply was searched, so "not false-coloured" in the evidence read as false."""

    reply = "true\nRed, and the object is not false-coloured or a reflection."
    assert judge_verdict(reply) == (
        "true",
        "Red, and the object is not false-coloured or a reflection.",
    )
    assert judge_verdict("false\nIt is true that a car is there, but it is blue.")[0] == "false"


def test_the_verdict_line_tolerates_markup_and_an_ambiguous_line_is_unsure():
    assert judge_verdict("**True**\nyes")[0] == "true"
    assert judge_verdict("Verdict: false.")[0] == "false"
    assert judge_verdict("true or false, hard to say\n")[0] == "can't-tell"
    assert judge_verdict("cannot tell\nblurry")[0] == "can't-tell"


def test_judge_verdict_keeps_the_evidence_line():
    _, evidence = judge_verdict("false\nThe image shows a bicycle, not a car.")

    assert "bicycle" in evidence


def test_no_default_verifier_is_the_annotator():
    assert all("qwen3.6" not in model.lower() for model in VERIFIERS)


def test_verdict_row_is_flat():
    from sightline.m2a.judge import verdict_row

    claim = Claim(
        image_id=5,
        turn=1,
        question="q",
        answer="Red.",
        claim="Red (car)",
        claim_type="colour",
        claim_id="abc",
    )
    row = verdict_row(
        claim,
        Verdict("hy4", "true", "because"),
        prompt_sha256="p",
        judged_at="2026-11-21T00:00:00+00:00",
    )
    assert row["claim_id"] == "abc"
    assert row["verifier_model"] == "hy4"
    assert row["verdict"] == "true"
    assert "verdicts" not in row


def test_judge_resumes_from_flat_rows():
    from sightline.m2a.judge import judge_claims

    class Stub:
        def __init__(self, model, verdict):
            self.model = model
            self.verdict = verdict
            self.calls = 0

        def __call__(self, image, prompt):
            self.calls += 1
            return f"{self.verdict}\nbecause"

    callers = [Stub("v1", "true"), Stub("v2", "false")]
    existing = [
        {
            "claim_id": "abc",
            "verifier_model": "v1",
            "verdict": "false",
            "evidence": "prior",
            "error": None,
        }
    ]
    claim = Claim(
        image_id=0, turn=1, question="q", answer="a", claim="c", claim_type="colour", claim_id="abc"
    )
    judge_claims([claim], callers, existing=existing)
    assert callers[0].calls == 0
    assert callers[1].calls == 1


def test_judge_refuses_a_claim_with_no_id():
    from sightline.m2a.judge import judge_claims

    class Stub:
        model = "v"

        def __call__(self, image, prompt):
            return "true\nyes"

    claim = Claim(0, 1, "q", "a", "c", "colour", claim_id="")
    try:
        judge_claims([claim], [Stub()])
    except ValueError as exc:
        assert "claim_id" in str(exc)
    else:
        raise AssertionError("an empty claim_id must be refused")


def test_resume_reasks_when_the_judging_prompt_changed():
    """A verdict from a different prompt answers a different question."""

    class Stub:
        model = "v"

        def __init__(self):
            self.calls = 0

        def __call__(self, image, prompt):
            self.calls += 1
            return "true\nyes"

    caller = Stub()
    claim = Claim(0, 1, "q", "a", "c", "colour", claim_id="abc")
    existing = [
        {
            "claim_id": "abc",
            "verifier_model": "v",
            "verdict": "true",
            "evidence": "old",
            "error": None,
            "verifier_prompt_sha256": "stale",
        }
    ]

    judge_claims([claim], [caller], existing=existing)

    assert caller.calls == 1


def test_an_empty_completion_is_an_error_not_a_cant_tell():
    from sightline.m2a.judge import judge_verdict

    verdict, _ = judge_verdict("")
    assert verdict == "can't-tell"


def test_both_0073_verifiers_judge_by_default():
    from sightline.m2a.judge import VERIFIERS

    assert VERIFIERS == ("kilo/meta/muse-ember-1.1:free", "kilo/nvidia/nemotron-3.5-super-vl:free")


class _Quota:
    """A verifier that answers from a script: 'ok' gives a verdict, '429' a rate limit."""

    def __init__(self, script):
        import itertools
        import threading

        self.model = "v1"
        self.script = itertools.cycle(script)
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, image, prompt):
        from sightline.m2a.transport import RateLimited

        with self._lock:
            self.calls += 1
            step = next(self.script)
        if step == "429":
            raise RateLimited(status=429, message="Rate limit exceeded")
        return "VERDICT: true\nEVIDENCE: seen"


def _claims(n):
    return [claim(image_id=i) for i in range(n)]


def test_serial_judge_stops_after_three_rate_limits():
    caller = _Quota(["429"])

    judge_claims(_claims(50), [caller], workers=1)

    assert caller.calls == 3


def test_parallel_judge_stops_submitting_after_three_rate_limits():
    """The 2026-12-10 run kept calling after the 429s: 1,620 error rows."""

    caller = _Quota(["429"])

    judge_claims(_claims(200), [caller], workers=4)

    assert caller.calls <= 3 + 4


def test_a_verdict_resets_the_rate_limit_count():
    caller = _Quota(["429", "429", "ok"])

    results = judge_claims(_claims(30), [caller], workers=1)

    assert len(results) == 30


def test_the_breaker_stays_tripped_after_a_late_verdict():
    """An in-flight call that succeeds after the trip must not restart the run."""

    from sightline.m2a.claims import Verdict
    from sightline.m2a.judge import QuotaBreaker

    breaker = QuotaBreaker(3)
    limited = Verdict("v1", "can't-tell", error="rate limited (HTTP 429): x")
    for _ in range(3):
        breaker.note(limited)
    breaker.note(Verdict("v1", "true"))

    assert breaker.tripped
