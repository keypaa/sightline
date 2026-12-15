"""Verify annotator claims against images, and measure blind-answerability.

Grounding is two separate questions (``DECISIONS/0049``):

1. **Does the annotator state falsehoods?** Each Q/A turn becomes one declarative
   claim naming its own referent, judged by two verifiers from families other than the
   annotator. Nothing is wrong unless a verifier says ``false``.
2. **Do the answers need the image at all?** Each question goes to a text-only model
   without the image. A question a blind model answers is a question that teaches the
  projector nothing visual.

A third check, **planted errors**, perturbs true claims and measures how often the
verifier catches them. The contradiction rate alone cannot detect a verifier that
acquiesces to everything.

    extract   conversation rows -> one claim per Q/A turn
    verify    claims -> verdicts from both verifiers, plus planted errors
    blind     questions -> text-only answers
    report    fold the three into a calibration summary

    PYTHONPATH=src python3 -m sightline.m2a.verify judge --planted planted.jsonl

The pieces live in ``claims`` (extraction, planted errors), ``judge`` (the verifier
and blind calls) and ``gate`` (the frozen thresholds and summaries).
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

from sightline.io import read_jsonl, write_jsonl
from sightline.m2a.claims import (
    Claim,
    Verdict,
    claim_from_row,
    claim_to_row,
    extract_claims,
    plant_errors,
    sample_claims,
)
from sightline.m2a.gate import gate_summary, summarise, summarise_blind
from sightline.m2a.ids import now_iso
from sightline.m2a.judge import (
    BLIND_MODEL,
    SERVED_SETTINGS,
    VERIFIERS,
    judge_blind,
    judge_claims,
    judge_verdict_prompt_sha256,
    pending_blind_claims,
    results_from_verdict_rows,
    verdict_row,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GROUNDING = Path("experiments/m2a_grounding")


def _write_claims(path: Path, claims: list[Claim]) -> None:
    stamp = now_iso()
    write_jsonl(
        path, [claim_to_row(c, source_run=c.source_run, extracted_at=stamp) for c in claims]
    )


def _read_claims(path: Path) -> list[Claim]:
    return [claim_from_row(row) for row in read_jsonl(path)]


def cmd_extract(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.conversations)
    claims = extract_claims(rows, args.images_dir, PROJECT_ROOT)
    _write_claims(args.out, claims)
    counts: dict[str, int] = {}
    for claim in claims:
        counts[claim.claim_type] = counts.get(claim.claim_type, 0) + 1
    print(f"[extract] {len(claims)} claims from {len(rows)} conversations")
    print(f"[extract] by type: {dict(sorted(counts.items()))}")
    print(f"[extract] -> {args.out}")
    return 0


def cmd_plant(args: argparse.Namespace) -> int:
    planted = plant_errors(_read_claims(args.claims), seed=args.seed)
    _write_claims(args.out, planted)
    print(f"[plant] {len(planted)} planted errors -> {args.out}")
    return 0


def _claims_to_judge(args: argparse.Namespace) -> list[Claim]:
    """Real claims, then planted ones; a sample draws from each separately, so the
    planted share stays what it was."""

    parts = [_read_claims(args.claims)] + ([_read_claims(args.planted)] if args.planted else [])
    if args.sample:
        parts = [sample_claims(part, args.sample, args.sample_seed) for part in parts]
    return [claim for part in parts for claim in part]


def _drop_error_rows(path: Path) -> list[dict[str, Any]]:
    """An error row is a gap, not a verdict: drop it so the claim is asked again."""

    rows = read_jsonl(path) if path.exists() else []
    keep = [row for row in rows if not row.get("error")]
    if len(keep) != len(rows):
        write_jsonl(path, keep)
    return keep


def _appender(path: Path):
    """A thread-safe writer of one verdict row per judgement, as it arrives."""

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    prompt_sha256 = judge_verdict_prompt_sha256()

    def on_verdict(claim: Claim, verdict: Verdict) -> None:
        row = verdict_row(claim, verdict, prompt_sha256=prompt_sha256, judged_at=now_iso())
        with lock, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    return on_verdict


def _caller(model: str, args: argparse.Namespace) -> Any:
    """A served model when --base-url is given (the RTX box, 0074), else opencode."""

    if getattr(args, "base_url", None):
        from sightline.m2a.served import ServedCaller

        settings = SERVED_SETTINGS.get(model, {})
        return ServedCaller(model, base_url=args.base_url, timeout=args.timeout, **settings)
    from sightline.m2a.transport import CliCaller

    return CliCaller(model, timeout=args.timeout)


def cmd_judge(args: argparse.Namespace) -> int:
    claims = _claims_to_judge(args)
    existing = _drop_error_rows(args.out)
    callers = [_caller(model, args) for model in args.models]
    judge_claims(
        claims, callers, existing=existing, on_verdict=_appender(args.out), workers=args.workers
    )
    # The summary covers every verdict on file, not only this invocation's calls,
    # and a partial run (stopped by a run of failures) must not report success.
    rows = [row for row in read_jsonl(args.out) if not row.get("error")]
    wanted = {claim.claim_id for claim in claims}
    results = [r for r in results_from_verdict_rows(rows) if r.claim.claim_id in wanted]
    summary = summarise([r for r in results if not r.claim.planted])
    complete = {(r["claim_id"], r["verifier_model"]) for r in rows}
    summary["n_unjudged"] = sum(
        1 for c in claims if any((c.claim_id, m) not in complete for m in args.models)
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if summary["n_unjudged"] else 0


def cmd_blind(args: argparse.Namespace) -> int:
    claims = _read_claims(args.claims)
    if args.sample:
        # Same draw as judge's real claims, so blind and vision answers pair.
        claims = sample_claims(claims, args.sample, args.sample_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # A quota failure is a gap, not a blind answer: only unanswered claims are asked.
    pending = pending_blind_claims(claims, args.out)
    with args.out.open("a", encoding="utf-8") as handle:

        def on_row(row: dict[str, Any]) -> None:
            handle.write(json.dumps(row) + "\n")
            handle.flush()

        judge_blind(pending, _caller(args.model, args), model=args.model, on_row=on_row)
    print(json.dumps(summarise_blind(read_jsonl(args.out)), indent=2), flush=True)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    # judge writes self-describing flat rows, so report needs no second file, and
    # planted claims are told apart by their flag.
    results = results_from_verdict_rows(read_jsonl(args.verdicts))
    summary = gate_summary(results, read_jsonl(args.blind))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if (summary["passes_contradiction"] and summary["passes_planted"]) else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="conversation rows -> claims")
    extract.add_argument("--conversations", type=Path, required=True)
    extract.add_argument("--images-dir", type=Path, default=Path("artifacts/m2a_images"))
    extract.add_argument("--out", type=Path, default=GROUNDING / "claims.jsonl")

    plant = sub.add_parser("plant", help="claims -> planted-error variants")
    plant.add_argument("--claims", type=Path, default=GROUNDING / "claims.jsonl")
    plant.add_argument("--out", type=Path, default=GROUNDING / "planted.jsonl")
    plant.add_argument("--seed", type=int, default=0)

    judge = sub.add_parser("judge", help="claims -> verifier verdicts")
    judge.add_argument("--claims", type=Path, default=GROUNDING / "claims.jsonl")
    judge.add_argument("--planted", type=Path, default=None)
    judge.add_argument("--models", nargs="+", default=list(VERIFIERS))
    judge.add_argument("--out", type=Path, default=GROUNDING / "verdicts.jsonl")
    judge.add_argument("--timeout", type=int, default=300)
    judge.add_argument(
        "--base-url", default=None, help="a vLLM server, e.g. http://localhost:8000/v1"
    )
    judge.add_argument("--workers", type=int, default=1, help="claims judged concurrently")
    judge.add_argument("--sample", type=int, default=0, help="judge at most N claims (0 means all)")
    judge.add_argument("--sample-seed", type=int, default=0)

    blind = sub.add_parser("blind", help="questions -> text-only answers")
    blind.add_argument("--claims", type=Path, default=GROUNDING / "claims.jsonl")
    blind.add_argument("--model", default=BLIND_MODEL)
    blind.add_argument(
        "--base-url", default=None, help="a vLLM server, e.g. http://localhost:8000/v1"
    )
    blind.add_argument("--timeout", type=int, default=300)
    blind.add_argument("--out", type=Path, default=GROUNDING / "blind.jsonl")
    blind.add_argument("--sample", type=int, default=0, help="blind at most N claims (0 means all)")
    blind.add_argument("--sample-seed", type=int, default=0)

    report = sub.add_parser("report", help="fold verdicts and blind rows into a summary")
    report.add_argument("--verdicts", type=Path, default=GROUNDING / "verdicts.jsonl")
    report.add_argument("--blind", type=Path, default=GROUNDING / "blind.jsonl")
    report.add_argument("--out", type=Path, default=GROUNDING / "summary.json")
    return parser


COMMANDS = {
    "extract": cmd_extract,
    "plant": cmd_plant,
    "judge": cmd_judge,
    "blind": cmd_blind,
    "report": cmd_report,
}


def main() -> int:
    args = _parser().parse_args()
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
