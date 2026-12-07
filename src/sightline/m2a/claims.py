"""Claims: one declarative statement per Q/A turn, and planted errors (DECISIONS/0049).

Each assistant answer becomes a claim naming its own referent, so a verifier can
judge it against the image without reading the conversation. Planted errors are
true claims perturbed (number, colour, noun) that a verifier must reject.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sightline.m2a.ids import claim_id

# Claim types reported separately; a single rate would hide which capability failed.
CLAIM_TYPES = ("existence", "count", "colour", "spatial", "text", "action")

VERDICT_TRUE = "true"
VERDICT_FALSE = "false"
VERDICT_UNSURE = "can't-tell"


_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_COLOURS = (
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "grey",
    "gray",
    "brown",
    "orange",
    "purple",
    "pink",
    "silver",
)

_SPATIAL = (
    "left",
    "right",
    "centre",
    "center",
    "top",
    "bottom",
    "above",
    "below",
    "behind",
    "front",
    "middle",
)


@dataclass
class Claim:
    """One declarative statement extracted from a Q/A turn."""

    image_id: Any
    turn: int
    question: str
    answer: str
    claim: str
    claim_type: str
    referent: str | None = None
    planted: bool = False
    original: str | None = None
    image_path: str | None = None
    claim_id: str = ""
    source_run: str = ""


@dataclass
class Verdict:
    """One verifier's judgement of one claim."""

    model: str
    verdict: str
    evidence: str = ""
    error: str | None = None


@dataclass
class ClaimResult:
    """A claim plus every verifier's verdict on it."""

    claim: Claim
    verdicts: list[Verdict] = field(default_factory=list)

    @property
    def contradicted(self) -> bool:
        return any(v.verdict == VERDICT_FALSE and not v.error for v in self.verdicts)

    @property
    def all_sure(self) -> bool:
        return bool(self.verdicts) and all(
            v.verdict in (VERDICT_TRUE, VERDICT_FALSE) and not v.error for v in self.verdicts
        )


def _matches_any(words, text: str) -> bool:
    return any(re.search(rf"\b{word}\b", text) for word in words)


# Checked in order: the first rule that matches names the claim type.
_TYPE_RULES = (
    ("count", lambda text: bool(re.search(r"\b(how many|number of|count)\b", text))
     or _matches_any(_COUNT_WORDS, text)),
    ("colour", lambda text: _matches_any(_COLOURS, text)),
    ("spatial", lambda text: _matches_any(_SPATIAL, text)),
    ("text", lambda text: bool(re.search(r"\b(what does .* say|text|word|sign|label)\b", text))),
    ("action", lambda text: bool(re.search(r"\b(doing|action|playing|holding|wearing)\b", text))),
)  # fmt: skip


def classify_claim(question: str, answer: str) -> str:
    """Pick the claim type from the question and answer wording."""

    text = f"{question} {answer}".lower()
    return next((name for name, rule in _TYPE_RULES if rule(text)), "existence")


def extract_claims(
    rows: list[dict[str, Any]],
    images_dir: Path | None = None,
    project_root: Path | None = None,
) -> list[Claim]:
    """One claim per Q/A turn, with the referent named explicitly.

    A turn whose assistant message does not state an answer is skipped and counted
    by the caller, not silently dropped.
    """

    claims: list[Claim] = []
    for row in rows:
        messages = row.get("messages") or []
        question = None
        turn = 0
        for message in messages:
            role = message.get("role")
            content = str(message.get("content") or "").strip()
            if role == "user":
                question = content
            elif role == "assistant" and question and content:
                turn += 1
                text = make_declarative(question, content)
                claims.append(
                    Claim(
                        image_id=row.get("id"),
                        turn=turn,
                        question=question,
                        answer=content,
                        claim=text,
                        claim_type=classify_claim(question, content),
                        image_path=resolve_image_path(row, images_dir, project_root),
                        # Computed from the same text that is stored, so the id and
                        # the claim can never disagree.
                        claim_id=claim_id(row.get("id"), turn, text),
                        source_run=str(row.get("run_id") or ""),
                    )
                )
                question = None
    return claims


def resolve_image_path(
    row: dict[str, Any], images_dir: Path | None, project_root: Path | None
) -> str | None:
    """Find the image a conversation row refers to, without guessing silently."""

    path = row.get("path") or row.get("image_path")
    if path and Path(path).exists():
        return str(path)
    name = row.get("file_name")
    if name and images_dir is not None:
        candidate = Path(images_dir) / name
        if candidate.exists():
            return str(candidate)
    # An unresolved image is not an error: the claim stays usable, and the
    # verifier reports it rather than the row vanishing.
    return None


def make_declarative(question: str, answer: str) -> str:
    """Turn a Q/A pair into a single statement that names its referent.

    The referent is what tells a verifier *what* the claim is about, so it has to be
    the counted or described thing, not the tail of the sentence. "How many tiers
    does the cake have?" must yield "tiers of the cake", not "cake have" — otherwise
    the verifier is guessing at the subject of the claim.
    """

    referent = _count_referent(question) or _general_referent(question)
    if referent:
        return f"{answer.rstrip('. ')} ({referent})"
    return answer.rstrip(". ")


def _count_referent(question: str) -> str | None:
    """The thing being counted, and what it belongs to, for a how-many question."""

    match = re.match(
        r"\s*how many\s+(.+?)\s+(?:does|do|are|is|can|will|would)\s+(.+?)\s*\?",
        question,
        flags=re.IGNORECASE,
    )
    if match:
        counted = match.group(1).strip()
        rest = match.group(2).strip()
        # Strip the trailing verb ("the cake have" -> "the cake") and a leading
        # "visible", which describes the verb rather than the holder.
        rest = re.sub(r"\s+(?:have|has|there)\s*$", "", rest).strip()
        rest = re.sub(r"^visible\s+", "", rest).strip()
        if rest.lower() in ("there", "there are"):
            rest = ""
        if not rest:
            return counted
        if rest.lower().startswith("the "):
            return f"{counted} of {rest}"
        return f"{counted} {rest}"

    match = re.match(r"\s*how many\s+(.+?)\s*\?", question, flags=re.IGNORECASE)
    return match.group(1).strip() if match else None


def _general_referent(question: str) -> str | None:
    """The noun phrase after a preposition or linking verb."""

    match = re.search(
        r"\b(?:about|of|is|are|does|do|for)\s+(?:the\s+)?(.+?)\s*\?",
        question,
        flags=re.IGNORECASE,
    )
    return match.group(1).strip(" .") if match else None


def _swap_colour(claim: str) -> str | None:
    for colour in _COLOURS:
        if re.search(rf"\b{colour}\b", claim, flags=re.IGNORECASE):
            other = "blue" if colour.lower() != "blue" else "red"
            return re.sub(rf"\b{colour}\b", other, claim, count=1, flags=re.IGNORECASE)
    return None


def _swap_count(claim: str) -> str | None:
    for word, value in _COUNT_WORDS.items():
        if re.search(rf"\b{word}\b", claim, flags=re.IGNORECASE):
            return re.sub(rf"\b{word}\b", str(value + 1), claim, count=1, flags=re.IGNORECASE)
    return re.sub(r"\b(\d+)\b", lambda m: str(int(m.group(1)) + 1), claim, count=1)


def _swap_noun(claim: str) -> str | None:
    nouns = ("car", "person", "dog", "cat", "bike", "motorcycle", "table", "chair")
    for noun in nouns:
        if re.search(rf"\b{noun}\b", claim, flags=re.IGNORECASE):
            other = "bicycle" if noun.lower() != "bicycle" else "car"
            return re.sub(rf"\b{noun}\b", other, claim, count=1, flags=re.IGNORECASE)
    return None


def plant_errors(claims: list[Claim], seed: int = 0) -> list[Claim]:
    """Return planted variants of true claims, for measuring verifier rejection."""

    planted: list[Claim] = []
    rng = random.Random(seed)
    for claim in claims:
        perturbed = _swap_colour(claim.claim) or _swap_count(claim.claim) or _swap_noun(claim.claim)
        if perturbed and perturbed != claim.claim:
            planted.append(
                Claim(
                    image_id=claim.image_id,
                    turn=claim.turn,
                    question=claim.question,
                    answer=claim.answer,
                    claim=perturbed,
                    claim_type=claim.claim_type,
                    referent=claim.referent,
                    planted=True,
                    original=claim.claim,
                    # A planted claim is a different statement, so it gets its own
                    # id; sharing the original's would collide in the verdict index.
                    claim_id=claim_id(claim.image_id, claim.turn, perturbed),
                    source_run=claim.source_run,
                    # Without the image the verifier can only guess, which would make
                    # the planted rejection rate measure nothing.
                    image_path=claim.image_path,
                )
            )
    rng.shuffle(planted)
    return planted


def _verdict_key(claim: Claim, model: str) -> tuple:
    return (claim.image_id, claim.turn, bool(claim.planted), model)


def claim_from_row(row: dict[str, Any]) -> Claim:
    return Claim(
        image_id=row.get("image_id", row.get("id")),
        turn=row.get("turn", 0),
        question=row.get("question", ""),
        answer=row.get("answer", ""),
        claim=row.get("claim", ""),
        claim_type=row.get("claim_type", "existence"),
        planted=bool(row.get("planted")),
        original=row.get("original"),
        image_path=row.get("image_path"),
        claim_id=row.get("claim_id", ""),
        source_run=row.get("source_run", ""),
    )


def claim_to_row(claim: Claim, *, source_run: str = "", extracted_at: str = "") -> dict[str, Any]:
    """Write a claim row in exactly the spec's schema.

    Verdict-shaped fields (``contradicted``, ``verdicts``) belong on verdict rows.
    Putting them here would make a claim file ambiguous about which layer it is.
    """

    return {
        "claim_id": claim.claim_id,
        "image_id": claim.image_id,
        "turn": claim.turn,
        "question": claim.question,
        "answer": claim.answer,
        "claim": claim.claim,
        "claim_type": claim.claim_type,
        "image_path": claim.image_path,
        "source_run": source_run,
        "extracted_at": extracted_at,
        "planted": claim.planted,
        "original": claim.original,
    }


def _result_to_row(result: ClaimResult) -> dict[str, Any]:
    return {
        "image_id": result.claim.image_id,
        "turn": result.claim.turn,
        "question": result.claim.question,
        "answer": result.claim.answer,
        "claim": result.claim.claim,
        "claim_type": result.claim.claim_type,
        "planted": result.claim.planted,
        "image_path": result.claim.image_path,
        "contradicted": result.contradicted,
        "verdicts": [
            {
                "model": v.model,
                "verdict": v.verdict,
                "evidence": v.evidence,
                "error": v.error,
            }
            for v in result.verdicts
        ],
    }


def sample_claims(claims: list[Claim], n: int, seed: int = 0) -> list[Claim]:
    """Take n claims reproducibly, spread across claim types.

    Judging every claim is unnecessary for a rate: a few hundred gives a tight
    interval, and the free verifiers are metered.
    """

    if n <= 0 or n >= len(claims):
        return list(claims)
    by_type: dict[str, list[Claim]] = {}
    for claim in claims:
        by_type.setdefault(claim.claim_type, []).append(claim)
    rng = random.Random(seed)
    per_type = max(1, n // max(1, len(by_type)))
    picked: list[Claim] = []
    for bucket in by_type.values():
        picked.extend(rng.sample(bucket, min(per_type, len(bucket))))
    rng.shuffle(picked)
    if len(picked) < n:
        chosen = {id(c) for c in picked}
        rest = [c for c in claims if id(c) not in chosen]
        picked.extend(rng.sample(rest, min(n - len(picked), len(rest))))
    return picked[:n]
