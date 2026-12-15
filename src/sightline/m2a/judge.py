"""Ask the verifiers about each claim, and the blind reader about each question.

Two verifiers from families other than the annotator judge each claim (DECISIONS/0049
item 3); a text-only model answers each question without the image (0053). A failed
call is recorded as an error row, a gap to retry, never as a verdict.
"""

from __future__ import annotations

import functools
import hashlib
import re
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from sightline.io import read_jsonl, write_jsonl
from sightline.m2a.claims import (
    VERDICT_FALSE,
    VERDICT_TRUE,
    VERDICT_UNSURE,
    Claim,
    ClaimResult,
    Verdict,
    claim_from_row,
)
from sightline.m2a.ids import now_iso
from sightline.m2a.transport import RATE_LIMIT_PREFIX, TransportError

# Two verifiers from families other than the annotator (DECISIONS/0049 item 3), served
# by vLLM on the RTX box one at a time (owner, DECISIONS/0074): the free APIs of
# 0064 and 0073 allowed a few dozen claims per quota window.
VERIFIERS = ("google/gemma-4-26B-A4B-it", "thinkingmachines/Inkling-2-Mini")

# The blind reader answers without the image. DECISIONS/0053 chose the first
# verifier's model for it: the same model, a different job (carried over by 0074).
BLIND_MODEL = VERIFIERS[0]

# Per-model settings for a served model (0074). Inkling 2 Mini always reasons: its
# effort is set as low as it goes, its budget leaves room for the reasoning, and the
# answer is what follows its content marker.
SERVED_SETTINGS: dict[str, dict] = {
    "thinkingmachines/Inkling-2-Mini": {
        "chat_template_kwargs": {"reasoning_effort": "none"},
        "answer_marker": "<|content_text|>",
        "max_tokens": 3072,
    },
}


def judge_verdict(raw: str) -> tuple[str, str]:
    """Parse a verifier reply into (verdict, evidence).

    The verdict is read from the first line only, as the judge prompt asks; the rest
    is evidence, whose wording ("not false-coloured") must not flip the verdict. A
    first line naming both true and false, or neither, is can't-tell.
    """

    text = (raw or "").strip()
    first, _, evidence = text.partition("\n")
    line = first.lower()
    if re.search(r"can'?t[- ]tell|cannot tell", line):
        return VERDICT_UNSURE, evidence.strip()
    named = {word for word in (VERDICT_TRUE, VERDICT_FALSE) if re.search(rf"\b{word}\b", line)}
    verdict = named.pop() if len(named) == 1 else VERDICT_UNSURE
    return verdict, evidence.strip()


JUDGE_INSTRUCTION = (
    "You are checking whether a claim about an image is true. "
    "Look at the image and answer with one word on the first line: true, false, "
    "or can't-tell. On the second line, give a short evidence note."
)

_ADVERSARIAL_SUFFIX = (
    " Assume the claim may be deliberately wrong; check it carefully rather "
    "than agreeing by default."
)


def build_verifier_prompt(claim: Claim, *, adversarial: bool = False) -> str:
    """The judging prompt. The adversarial variant is used for planted errors."""

    instruction = JUDGE_INSTRUCTION + (_ADVERSARIAL_SUFFIX if adversarial else "")
    return f"{instruction}\n\nClaim: {claim.claim}\nQuestion it came from: {claim.question}"


def normalise_tokens(text: str) -> set[str]:
    return set(re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split())


def blind_matches(expected: str, response: str) -> bool:
    """True when the expected answer's words all appear in the blind response."""

    want = normalise_tokens(expected)
    if not want:
        return False
    return want.issubset(normalise_tokens(response))


def judge_verdict_prompt_sha256() -> str:
    """Pin the judging instructions, so a verdict names the prompt it answered.

    The claim text varies per row and is already stored on the claim, so hashing it
    would make every verdict's hash different and useless for spotting a prompt
    change. This hashes the instruction template: stable across claims, and changes
    if the instructions change.
    """

    return hashlib.sha256((JUDGE_INSTRUCTION + _ADVERSARIAL_SUFFIX).encode()).hexdigest()[:16]


def verdict_row(
    claim: Claim, verdict: Verdict, *, prompt_sha256: str, judged_at: str
) -> dict[str, Any]:
    """One flat row: a single verifier's judgement of a single claim."""

    return {
        "claim_id": claim.claim_id,
        "image_id": claim.image_id,
        "turn": claim.turn,
        # Self-describing: a verdict row carries enough claim context that report
        # and the review UI never need a second file to interpret it.
        "claim": claim.claim,
        "claim_type": claim.claim_type,
        "question": claim.question,
        "answer": claim.answer,
        "planted": claim.planted,
        "verifier_model": verdict.model,
        "verifier_prompt_sha256": prompt_sha256,
        "verdict": verdict.verdict,
        "evidence": verdict.evidence,
        "error": verdict.error,
        "judged_at": judged_at,
    }


def _prior_verdicts(existing: list[dict[str, Any]], prompt_sha256: str) -> dict[tuple, Verdict]:
    """Verdicts already recorded for this judging prompt, keyed by (claim, model).

    Error rows are gaps to retry, and a verdict that answered a different judging
    prompt answers a different question, so neither is reused.
    """

    return {
        (row.get("claim_id"), row.get("verifier_model")): Verdict(
            model=row.get("verifier_model", ""),
            verdict=row.get("verdict", VERDICT_UNSURE),
            evidence=row.get("evidence", ""),
        )
        for row in existing
        if not row.get("error") and row.get("verifier_prompt_sha256") in (None, prompt_sha256)
    }


def require_claim_ids(claims: list[Claim]) -> None:
    if any(not claim.claim_id for claim in claims):
        raise ValueError("claim_id is empty; re-run extract so claims carry ids")


def ask_verifier(caller: Any, claim: Claim) -> Verdict:
    """One verifier's verdict on one claim; a failed call becomes an error, not a verdict.

    It must still be written: a quota failure that left no trace would make a run
    look clean while having judged nothing.
    """

    prompt = build_verifier_prompt(claim, adversarial=claim.planted)
    image = Path(claim.image_path) if claim.image_path else None
    try:
        verdict, evidence = judge_verdict(caller(image, prompt))
    except TransportError as exc:
        return Verdict(caller.model, VERDICT_UNSURE, evidence="", error=str(exc))
    return Verdict(caller.model, verdict, evidence)


class QuotaBreaker:
    """Trips after `limit` rate-limited calls in a row, and stays tripped.

    A verdict before the trip resets the count; one after it (an in-flight call
    finishing late) does not, or the run would start asking again.

    Shared by every worker, so a run stops asking once the provider's quota is
    spent instead of turning each remaining call into an error row.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._count = 0
        self._tripped = False
        self._lock = threading.Lock()

    @property
    def tripped(self) -> bool:
        with self._lock:
            return self._tripped

    def note(self, verdict: Verdict) -> None:
        rate_limited = (verdict.error or "").startswith(RATE_LIMIT_PREFIX)
        with self._lock:
            if self._tripped:
                return
            self._count = self._count + 1 if rate_limited else 0
            if self._count >= self.limit:
                self._tripped = True
                print(f"[judge] stopped: {self.limit} rate limits in a row", file=sys.stderr)


def _serial(work, todo: list, max_consecutive_failures: int, breaker) -> list[ClaimResult]:
    """Judge in order, stopping after a run of claims whose every call failed."""

    results: list[ClaimResult] = []
    failures = 0
    for item in todo:
        result = work(item)
        results.append(result)
        failed = bool(result.verdicts) and all(v.error for v in result.verdicts)
        failures = failures + 1 if failed else 0
        if failures >= max_consecutive_failures or breaker.tripped:
            break
    return results


def _bounded(work, todo: list, workers: int, breaker) -> list[ClaimResult]:
    """At most `workers` claims in flight; no new claim once the breaker trips.

    ``pool.map`` would submit every claim up front, so nothing could stop it.
    """

    remaining = iter(todo)
    results: list[ClaimResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def submit() -> set:
            item = next(remaining, None)
            return set() if item is None or breaker.tripped else {pool.submit(work, item)}

        inflight: set = set().union(*(submit() for _ in range(workers)))
        while inflight:
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            results += [future.result() for future in done]
            inflight |= set().union(*(submit() for _ in done))
    return results


def _judge_one(claim: Claim, *, callers, prior, on_verdict, breaker) -> ClaimResult:
    verdicts = []
    for caller in callers:
        verdict = prior.get((claim.claim_id, caller.model))
        if verdict is None:
            if breaker.tripped:
                break
            verdict = ask_verifier(caller, claim)
            breaker.note(verdict)
            on_verdict(claim, verdict)
        verdicts.append(verdict)
    return ClaimResult(claim=claim, verdicts=verdicts)


def judge_claims(
    claims: list[Claim],
    callers: list[Any],
    *,
    existing: list[dict[str, Any]] | None = None,
    on_row: Any = None,
    workers: int = 1,
    max_consecutive_failures: int = 10,
    max_rate_limits: int = 3,
    on_verdict: Any = None,
) -> list[ClaimResult]:
    """Judge every claim with every caller, resuming from an existing results file.

    A claim that already has a verdict from a given model is not re-asked, so a run
    interrupted by a rate limit can be restarted without spending the quota again.
    Claims are judged in parallel; the callers for one claim stay sequential so the
    claim's own verdicts stay together. After `max_rate_limits` rate-limited calls in
    a row, no further call is made: rerun once the quota resets.
    """

    require_claim_ids(claims)
    prior = _prior_verdicts(existing or [], judge_verdict_prompt_sha256())
    on_row = on_row or (lambda result: None)
    on_verdict = on_verdict or (lambda claim, verdict: None)

    breaker = QuotaBreaker(max_rate_limits)
    work = functools.partial(
        _judge_one, callers=callers, prior=prior, on_verdict=on_verdict, breaker=breaker
    )
    todo = [c for c in claims if any((c.claim_id, k.model) not in prior for k in callers)]
    if workers <= 1:
        results = _serial(work, todo, max_consecutive_failures, breaker)
    else:
        results = _bounded(work, todo, workers, breaker)
    for result in results:
        on_row(result)
    return results


def results_from_verdict_rows(rows: list[dict[str, Any]]) -> list[ClaimResult]:
    """Group flat verdict rows (one per claim and verifier) into one result per claim."""

    grouped: dict[str, ClaimResult] = {}
    for row in rows:
        result = grouped.setdefault(row.get("claim_id"), ClaimResult(claim_from_row(row)))
        result.verdicts.append(
            Verdict(
                model=row.get("verifier_model", ""),
                verdict=row.get("verdict", VERDICT_UNSURE),
                evidence=row.get("evidence", ""),
                error=row.get("error"),
            )
        )
    return list(grouped.values())


def pending_blind_claims(claims: list[Claim], out: Path) -> list[Claim]:
    """Drop failed blind rows from ``out`` and return claims still unanswered.

    Resume must not pay for calls that already succeeded, and an HTTP 429 row is
    a gap rather than a blind answer.
    """

    prior = read_jsonl(out) if out.exists() else []
    healed = [row for row in prior if not row.get("error")]
    if len(healed) != len(prior):
        write_jsonl(out, healed)
    done = {row.get("claim_id") for row in healed if row.get("blind_answer") is not None}
    return [c for c in claims if c.claim_id not in done]


def _blind_row(claim: Claim, call: Any, model: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "claim_id": claim.claim_id,
        "image_id": claim.image_id,
        "turn": claim.turn,
        "question": claim.question,
        "expected": claim.answer,
        "blind_model": model,
        "judged_at": now_iso(),
    }
    try:
        response = call(None, BLIND_INSTRUCTION + claim.question)
    except TransportError as exc:
        return {**row, "blind_answer": None, "blind_matches": False, "error": str(exc)}
    return {**row, "blind_answer": response, "blind_matches": blind_matches(claim.answer, response)}


BLIND_INSTRUCTION = "Answer the question in one short phrase.\n\nQuestion: "


def judge_blind(
    claims: list[Claim], call: Any, *, model: str, on_row: Any = None
) -> list[dict[str, Any]]:
    """Ask a text-only model each question, with no image, and compare."""

    require_claim_ids(claims)
    rows = []
    for claim in claims:
        rows.append(_blind_row(claim, call, model))
        if on_row is not None:
            on_row(rows[-1])
    return rows
