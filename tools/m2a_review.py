"""Calibration review UI: a human checks machine judgements against images.

This is an instrument, not a convenience (``DECISIONS/0049``): the owner's review
set is sampled across verifier strata, and the recorded decisions become the
human-side evidence for the verifier's accuracy.

    python tools/m2a_review.py --verdicts verdicts.jsonl --images-dir artifacts/m2a_images \
        --out /tmp/review.html
    python tools/m2a_review.py --merge m2a_review_decisions.json

The page is self-contained, reads images over absolute file:// URLs, and stores
decisions in browser local storage. Export writes a JSON file of decisions.

Usage:
    m2a_review.py [-h] [--verdicts PATH] [--claims PATH] [--images-dir PATH] [--out PATH]
                  [--title TEXT] [--sample N] [--seed N]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from sightline.io import read_jsonl, write_jsonl
from sightline.m2a.ids import now_iso

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VERDICT_LABEL = {"true": "supported", "false": "contradicted", "can't-tell": "unsure"}


def _verdict_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group the judge's flat verdict rows into one card per claim.

    judge writes one row per (claim, verifier). The page needs one card showing all
    verdicts for a claim, so the flat rows are gathered by claim_id here.
    """

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        grouped.setdefault(row.get("claim_id") or str(row.get("id")), []).append(row)

    cards: list[dict[str, Any]] = []
    for cid, rows in grouped.items():
        first = rows[0]
        verdicts = [
            {
                "model": row.get("verifier_model", ""),
                "verdict": row.get("verdict", "can't-tell"),
                "evidence": row.get("evidence", ""),
                "error": row.get("error"),
            }
            for row in rows
        ]
        cards.append(
            {
                "claim_id": cid,
                "image_id": first.get("image_id") or first.get("id"),
                "turn": first.get("turn"),
                "claim": first.get("claim", ""),
                "claim_type": first.get("claim_type", "unknown"),
                "planted": bool(first.get("planted")),
                "verdicts": verdicts,
                "contradicted": any(v["verdict"] == "false" for v in verdicts),
                "path": first.get("image_path") or first.get("path"),
            }
        )
    return cards


def _stratum(row: dict[str, Any]) -> str | None:
    verdicts = {v.get("verdict") for v in row["verdicts"]}
    if len(verdicts) > 1:
        return "disagree"
    return {frozenset({"true"}): "agree_true", frozenset({"false"}): "agree_false"}.get(
        frozenset(verdicts)
    )


def stratify(rows: list[dict[str, Any]], sample: int, seed: int) -> list[dict[str, Any]]:
    """Sample the three strata of DECISIONS/0049 item 10, so the review measures the verifiers.

    Half the budget goes to disagreement, the informative stratum; the rest is split
    between agreement-true and agreement-false, so acquiescence stays visible. Any
    budget a small stratum leaves unused is filled from the remaining rows.
    """

    if sample <= 0 or sample >= len(rows):
        return rows
    strata: dict[str | None, list[dict[str, Any]]] = {}
    for row in rows:
        strata.setdefault(_stratum(row), []).append(row)
    n_disagree = max(1, sample // 2)
    n_each = max(1, (sample - n_disagree) // 2)
    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    for name, n in (("disagree", n_disagree), ("agree_true", n_each), ("agree_false", n_each)):
        pool = strata.get(name, [])
        picked.extend(rng.sample(pool, min(n, len(pool))))
    leftovers = [r for r in rows if r not in picked]
    picked.extend(rng.sample(leftovers, min(sample - len(picked), len(leftovers))))
    return picked[:sample]


def _verdict_html(verdicts: list[dict[str, Any]]) -> str:
    if not verdicts:
        return '<p class="muted">no verifier ran</p>'
    parts = []
    for verdict in verdicts:
        label = VERDICT_LABEL.get(str(verdict.get("verdict")), str(verdict.get("verdict")))
        model = str(verdict.get("model", "verifier")).split("/")[-1]
        evidence = str(verdict.get("evidence") or "").strip()
        parts.append(
            f'<li><span class="tag tag-{label}">{label}</span>'
            f'<span class="model">{model}</span>'
            f'<span class="evidence">{evidence or "—"}</span></li>'
        )
    return "<ul class='verdicts'>" + "".join(parts) + "</ul>"


def _card_verdict(row: dict[str, Any]) -> str:
    """The card's overall status, for the left colour bar and the badge."""

    verdicts = [str(v.get("verdict")) for v in (row.get("verdicts") or [])]
    if not verdicts:
        return "mixed"
    if any(v == "false" for v in verdicts):
        return "contradicted" if all(v == "false" for v in verdicts) else "mixed"
    if all(v == "true" for v in verdicts):
        return "supported"
    return "unsure"


def _image_html(row: dict[str, Any], images_dir: Path) -> str:
    # No fallback on image_id: it is the corpus row id, not the COCO file name, so a
    # guessed path would show some other photo (found 2026-12-16).
    image_path = row.get("path")
    candidate = Path(image_path) if image_path else None
    if candidate is not None and not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    if candidate is None or not candidate.exists():
        return '<div class="noimg">image not found</div>'
    return f'<img loading="lazy" src="{candidate.as_uri()}" alt="image {row.get("image_id")}">'


def _card_html(row: dict[str, Any], images_dir: Path) -> str:
    image_id = row.get("image_id")
    turn = row.get("turn", "")
    claim_id = row.get("claim_id") or ""
    planted = '<span class="tag tag-planted">planted</span>' if row["planted"] else ""
    card_verdict = _card_verdict(row)
    # DECISIONS/0081: the reviewer judges the gate's verdict, not each verifier.
    gate = "false" if row["contradicted"] else "true"
    return f"""<article class="card" data-id="{image_id}" data-turn="{turn}"
     data-claim-id="{claim_id}" data-verdict="{card_verdict}">
  <div class="image">{_image_html(row, images_dir)}</div>
  <div class="body">
    <div class="head">
      <span class="type">{row["claim_type"]}</span>{planted}
      <span class="tag tag-{card_verdict}">{card_verdict}</span>
      <span class="idx">#{image_id} · turn {turn}</span>
    </div>
    <p class="claim">{row["claim"]}</p>
    {_verdict_html(row["verdicts"])}
    <p class="gate">Gate verdict: <strong>{gate}</strong>
      <span class="muted">(false if either verifier says false)</span></p>
    <div class="decision">
      <span class="prompt">Your call</span>
      <button class="agree" data-claim-id="{claim_id}">Gate right</button>
      <button class="wrong" data-claim-id="{claim_id}">Gate wrong</button>
    </div>
  </div>
</article>"""


def render(rows: list[dict[str, Any]], out: Path, images_dir: Path, title: str) -> None:
    """Write a single self-contained page."""

    cards = [_card_html(row, images_dir) for row in rows]
    template = (Path(__file__).parent / "m2a_review_template.html").read_text()
    # The cards belong inside <main>, before its closing tag. Appending them after
    # it would leave <main> empty: the page then has no content padding, and the
    # cards render flush against the viewport edge.
    marker = "</main>"
    head, tail = template.split(marker, 1)
    out.write_text(
        head.replace("<title>M2a calibration review</title>", f"<title>{title}</title>")
        + "\n".join(cards)
        + marker
        + tail,
        encoding="utf-8",
    )


def fill_image_paths(rows: list[dict[str, Any]], claims_path: Path) -> list[dict[str, Any]]:
    """Take each card's image path from the claims file: verdict rows may not carry one."""

    if not Path(claims_path).exists():
        return rows
    paths = {r.get("claim_id"): r.get("image_path") for r in read_jsonl(claims_path)}
    return [{**row, "path": row.get("path") or paths.get(row["claim_id"])} for row in rows]


def _claim_ids_by_pair(claims_path: Path | None) -> dict[tuple, str]:
    if claims_path is None or not Path(claims_path).exists():
        return {}
    return {(r.get("image_id"), r.get("turn")): r.get("claim_id") for r in read_jsonl(claims_path)}


def merge_decisions(
    export: dict,
    out: Path,
    *,
    reviewer: str,
    reviewed_at: str,
    claims_path: Path | None = None,
) -> tuple[int, int]:
    """Fold a review-page export into decisions.jsonl: one row per claim, the last call wins.

    The page carries ``claim_id``; an export without one is resolved through the
    claims file by ``(image_id, turn)``, and rejected when that fails, because an
    orphan decision would count toward human agreement without being checked.
    Returns (rows added or changed, rows rejected).
    """

    by_pair = _claim_ids_by_pair(claims_path)
    rows = {row["claim_id"]: row for row in read_jsonl(out)} if out.exists() else {}
    changed = rejected = 0
    for entry in export.get("decisions") or []:
        pair = (entry.get("image_id"), entry.get("turn"))
        claim_id = entry.get("claim_id") or by_pair.get(pair)
        if claims_path is not None and claim_id is None:
            rejected += 1
        elif rows.get(claim_id, {}).get("decision") != entry.get("decision"):
            rows[claim_id] = {
                "claim_id": claim_id,
                "image_id": pair[0],
                "turn": pair[1],
                "decision": entry.get("decision"),
                "truth": entry.get("truth"),
                "reviewer": reviewer,
                "reviewed_at": reviewed_at,
            }
            changed += 1
    write_jsonl(out, list(rows.values()))
    return changed, rejected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verdicts",
        type=Path,
        default=Path("experiments/m2a_grounding/verdicts.jsonl"),
        help="judge output, one row per claim and verifier: the cards are built from it",
    )
    parser.add_argument(
        "--claims",
        type=Path,
        default=Path("experiments/m2a_grounding/claims.jsonl"),
        help="resolves an export without claim_id during --merge",
    )
    parser.add_argument("--images-dir", type=Path, default=Path("artifacts/m2a_images"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/opencode/m2a_review.html"))
    parser.add_argument("--title", default="M2a calibration review")
    parser.add_argument("--sample", type=int, default=50, help="items to show; 0 means all")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--merge", type=Path, default=None, help="fold this review export into decisions.jsonl"
    )
    parser.add_argument(
        "--decisions-out",
        type=Path,
        default=Path("experiments/m2a_grounding/decisions.jsonl"),
        help="where merge writes decisions.jsonl",
    )
    parser.add_argument("--reviewer", default="owner")
    args = parser.parse_args()

    if args.merge is not None:
        export = json.loads(args.merge.read_text())
        added, rejected = merge_decisions(
            export,
            args.decisions_out,
            reviewer=args.reviewer,
            reviewed_at=now_iso(),
            claims_path=args.claims,
        )
        print(f"[merge] {added} decisions written, {rejected} rejected", flush=True)
        return 0 if rejected == 0 else 1

    rows = _verdict_rows(read_jsonl(args.verdicts))
    if not rows:
        print(f"[review] no verdict rows in {args.verdicts}", flush=True)
        return 1
    selected = fill_image_paths(stratify(rows, args.sample, args.seed), args.claims)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render(selected, args.out, args.images_dir, args.title)
    print(f"[review] {len(selected)} of {len(rows)} claims -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
