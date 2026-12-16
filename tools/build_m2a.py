#!/usr/bin/env python3
"""Build the M2a corpus stage by stage, resumably.

Each stage reads the previous stage's JSONL and writes its own, so a crash costs
one stage and any stage can be re-run alone.

    python tools/build_m2a.py index     --annotations instances_train2017.json
    python tools/build_m2a.py filter
    python tools/build_m2a.py fetch     --cache artifacts/m2a_images --write-checksums --seed 0
    python tools/build_m2a.py annotate  --revision REV --quantization fp8 \
        --engine-version VER --chat-template-sha256 HASH
    python tools/m2a_decontaminate.py         # exact + SSCD against BLINK and MMMU-Pro (0070)
    python tools/build_m2a.py manifest        # excludes what decontaminate flagged

Every stage prints how many records came in, how many were kept and how many were
dropped, so a licence drop is a number rather than an absence.
"""

from __future__ import annotations

import argparse
import functools
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sightline.io import read_jsonl, write_jsonl
from sightline.m2a.coco_index import read_annotations
from sightline.m2a.images import content_hash, dedupe, dhash, fetch, stage_images
from sightline.m2a.licence import classify
from sightline.m2a.manifest import manifest, splits, usable_records
from sightline.m2a.sample import sample_subset

COCO_IMAGE_URL = "http://images.cocodataset.org/train2017/"
DEFAULT_ROOT = Path("experiments/m2a_build")
DEFAULT_ANNOTATOR = "Qwen/Qwen3.6-27B-FP8"
DEFAULT_BASE_URL = "http://localhost:8000/v1"
ANNOTATE_ENGINE = "vllm"


def report(stage: str, incoming: int, kept: int, dropped: int, **extra) -> None:
    print(f"[{stage}] in={incoming} kept={kept} dropped={dropped} {extra}", flush=True)


def cmd_stage_images(args: argparse.Namespace) -> int:
    records = read_jsonl(args.manifest)
    if not records:
        print(f"[stage-images] no manifest at {args.manifest}", flush=True)
        return 2
    if args.limit:
        records = records[: args.limit]
    counts = stage_images(records, args.cache, _get, workers=args.workers)
    print(
        f"[stage-images] present={counts['n_present']} "
        f"downloaded={counts['n_downloaded']} failed={counts['n_failed']}",
        flush=True,
    )
    return 1 if counts["n_failed"] else 0


def cmd_index(args: argparse.Namespace) -> int:
    records, table = read_annotations(Path(args.annotations))
    rows = [{**r, "url": COCO_IMAGE_URL + r["file_name"]} for r in records]
    write_jsonl(args.root / "index.jsonl", rows)
    print(f"[index] images={len(rows)} licences={len(table)}")
    return 0


def cmd_filter(args: argparse.Namespace) -> int:
    incoming = read_jsonl(args.root / "index.jsonl")
    kept, dropped = classify(incoming)
    write_jsonl(args.root / "filtered.jsonl", kept)
    write_jsonl(args.root / "dropped.jsonl", dropped)
    report("filter", len(incoming), len(kept), len(dropped))
    return 0


def _fetch_one(record: dict, cache: Path) -> tuple[dict, str | None]:
    """Fetch one image; a failure becomes a drop reason, never a crash of the stage."""

    try:
        path = fetch(record, cache, _get)
    except Exception as exc:
        return record, f"fetch-failed: {type(exc).__name__}: {exc}"
    return {**record, "path": str(path), "sha256": content_hash(path)}, None


def _fetch_all(incoming: list[dict], cache: Path, workers: int) -> tuple[list, list]:
    kept, dropped = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work = functools.partial(_fetch_one, cache=cache)
        for done, (row, failure) in enumerate(pool.map(work, incoming), start=1):
            if failure:
                dropped.append({**row, "drop_reason": failure})
            else:
                kept.append(row)
            if done % 500 == 0:
                print(f"[fetch] {done}/{len(incoming)}", flush=True)
    return kept, dropped


def cmd_fetch(args: argparse.Namespace) -> int:
    available = read_jsonl(args.root / "filtered.jsonl")
    incoming = available
    if args.limit and args.limit < len(available):
        incoming = sample_subset(list(available), args.limit, seed=args.seed)
        print(f"[fetch] sampled {len(incoming)} of {len(available)}", flush=True)
    kept, dropped = _fetch_all(incoming, Path(args.cache), args.workers)
    hashes = {i: (r["sha256"], dhash(Path(r["path"]))) for i, r in enumerate(kept)}
    keyed = [{**r, "id": i, "order_seed": args.seed} for i, r in enumerate(kept)]
    deduped, dupes = dedupe(keyed, hashes)
    if getattr(args, "write_checksums", False):
        # Persist the observed hash so a later re-fetch can detect a changed file.
        deduped = [{**r, "expected_sha256": r["sha256"]} for r in deduped]
    write_jsonl(args.root / "fetched.jsonl", deduped)
    write_jsonl(args.root / "fetch_dropped.jsonl", dropped)
    report(
        "fetch",
        len(incoming),
        len(deduped),
        len(dropped) + len(dupes),
        duplicates=len(dupes),
        bad_images=len(dropped),
    )
    return 0


def _get(url: str) -> bytes:
    """Fetch one URL with the standard library: `requests` is not a project dependency.

    A failure raises an OSError (URLError, HTTPError), which staging records as a
    failed image instead of crashing the stage.
    """

    import urllib.request

    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def _annotation_queue(args: argparse.Namespace) -> tuple[list, list, list, list]:
    """(incoming in corpus order, done rows, all pending, pending this run)."""

    from sightline.m2a.annotate import pending_records
    from sightline.m2a.order import apply_order, read_order

    incoming = read_jsonl(args.root / "fetched.jsonl")
    order_path = args.root / "order.jsonl"
    if order_path.exists():
        # Resume must follow the recorded corpus order, not the order rows happened
        # to be completed in; filter pending only after applying it.
        incoming = apply_order(incoming, read_order(order_path))
    done_rows = read_jsonl(args.root / "conversations.jsonl")
    pending_all = pending_records(incoming, done_rows)
    pending = pending_all[: args.limit] if args.limit else pending_all
    return incoming, done_rows, pending_all, pending


def _annotator(args: argparse.Namespace, incoming: list[dict]) -> dict:
    """The annotator identity every row of this run carries, built once."""

    from sightline.m2a.annotate import prompt_hash
    from sightline.m2a.provenance import annotator_fields

    # fetch pins order_seed on each kept row. Read it back rather than assuming the
    # annotate run used the same seed that generated order.jsonl.
    order_seed = incoming[0].get("order_seed", args.seed) if incoming else args.seed
    return annotator_fields(
        model=args.model,
        revision=args.revision,
        quantization=args.quantization,
        engine=ANNOTATE_ENGINE,
        engine_version=args.engine_version,
        prompt_sha256=prompt_hash(),
        chat_template_sha256=args.chat_template_sha256,
        seed=args.seed,
        order_seed=order_seed,
        temperature=args.temperature,
    )


def _annotate_one(record: dict, *, model: str, call, annotator: dict, run_id: str) -> dict:
    from sightline.m2a.annotate import annotate_row, annotate_with_retry, failed_row
    from sightline.m2a.ids import now_iso
    from sightline.m2a.transport import RateLimited

    try:
        result = annotate_with_retry(model, Path(record["path"]), call, annotator=annotator)
        return annotate_row(record, result, run_id=run_id, created_at=now_iso())
    except RateLimited:
        # The only failure allowed to stop the pool: a quota error needs the whole
        # run to pause, not just this image.
        raise
    except Exception as exc:
        # Nothing else may stop the corpus. A bad image, an empty completion, a
        # decode error: each becomes a failed row that resume will retry, with its
        # type recorded so an unexpected path is visible in the data.
        return failed_row(
            record, f"{type(exc).__name__}: {exc}", run_id=run_id, created_at=now_iso()
        )


class _ConversationWriter:
    """Append each annotated row as it arrives, refusing a second annotator."""

    def __init__(self, out: Path, done_rows: list[dict], n_pending: int) -> None:
        from sightline.m2a.annotate import declared_identity

        self.out = out
        # Computed once: rescanning every prior row per write is quadratic.
        self.identity = declared_identity(done_rows)
        self.n_pending = n_pending
        self.finished = 0
        self.failures: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, row: dict) -> None:
        from sightline.m2a.annotate import check_single_annotator

        with self.lock:
            check_single_annotator(self.identity, row)
            with self.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            if not row["parsed"]:
                # Unparsed rows stay in conversations.jsonl so resume retries them;
                # this list is the per-run audit of what came back unusable.
                self.failures.append(row)
            self.finished += 1
            if self.finished % 50 == 0:
                print(
                    f"[annotate] {self.finished}/{self.n_pending} unparsed={len(self.failures)}",
                    flush=True,
                )


def cmd_annotate(args: argparse.Namespace) -> int:
    from sightline.m2a.ids import new_run_id
    from sightline.m2a.local_transport import LocalVLLM
    from sightline.m2a.transport import retry_loop

    incoming, done_rows, pending_all, pending = _annotation_queue(args)
    # The call-time model wins in LocalVLLM, so pass the same string annotate_one
    # records; the POST payload and the row provenance cannot disagree. Thinking is
    # off: Qwen3.6 thinks by default and reasoning can use the whole token budget.
    call = LocalVLLM(
        args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        chat_template_kwargs={"enable_thinking": False},
    )
    work = functools.partial(
        _annotate_one,
        model=args.model,
        call=call,
        annotator=_annotator(args, incoming),
        run_id=new_run_id(),  # one identity per invocation
    )
    writer = _ConversationWriter(args.root / "conversations.jsonl", done_rows, len(pending))
    completed, waits = retry_loop(
        pending,
        work,
        writer,
        workers=args.workers,
        empty_limit=args.empty_limit,
        wait_seconds=args.wait_seconds,
        max_waits=args.max_waits,
    )
    write_jsonl(args.root / "annotate_failures.jsonl", writer.failures)
    report(
        "annotate",
        len(incoming),
        completed,
        len(writer.failures),
        already_done=len(incoming) - len(pending_all),
        attempted=len(pending),
        waits=waits,
        workers=args.workers,
        empty_limit=args.empty_limit,
    )
    if completed < len(pending):
        print("[annotate] partial results kept; re-run this stage to resume", flush=True)
        return 1
    return 0


def _recount(rows: list[dict], eligible: dict, assigned: dict, seed: int) -> tuple[list, dict]:
    from sightline.m2a.coco_counts import coco_id, count_turn, replace_count_turns

    out, stats = [], {"replaced": 0, "count_turns_dropped_only": 0, "left_empty": 0}
    for row in rows:
        image = coco_id(row["file_name"])
        turn = count_turn(image, eligible.get(image, {}), assigned.get(image), seed)
        new = replace_count_turns(row, turn)
        if new is None:
            stats["left_empty"] += 1
            continue
        stats["replaced"] += int("count_turn" in new)
        stats["count_turns_dropped_only"] += int(
            "count_turn" not in new and len(new["messages"]) < len(row["messages"])
        )
        out.append(new)
    return out, stats


def _eligible_with_count_turns(tables: dict, instances: Path) -> dict:
    from sightline.m2a.coco_counts import coco_id, eligible_counts, has_count_turn, index_instances

    rows = {coco_id(r["file_name"]): r for part in tables.values() for r in part}
    index = index_instances(json.loads(instances.read_text()), set(rows))
    eligible = {image: eligible_counts(index.get(image, [])) for image in rows}
    return {i: e for i, e in eligible.items() if e and has_count_turn(rows[i])}


def cmd_coco_counts(args: argparse.Namespace) -> int:
    """Replace annotator count turns with balanced COCO instance counts (DECISIONS/0076).

    One assignment covers every file, so an image gets the same turn in the corpus
    and in its split.
    """

    from sightline.m2a.coco_counts import assign_counts

    tables = {name: read_jsonl(args.root / name) for name in args.files}
    eligible = _eligible_with_count_turns(tables, Path(args.instances))
    assigned = assign_counts(eligible, args.seed)
    print(f"[coco-counts] eligible images={len(eligible)} assigned={len(assigned)}", flush=True)
    for name, rows in tables.items():
        out, stats = _recount(rows, eligible, assigned, args.seed)
        write_jsonl(args.root / name.replace(".jsonl", f"{args.suffix}.jsonl"), out)
        report(f"coco-counts {name}", len(rows), len(out), len(rows) - len(out), **stats)
    return 0


def cmd_corpus_manifest(args: argparse.Namespace) -> int:
    from sightline.m2a.corpus_manifest import build

    result = build(args.root)
    (args.root / "corpus-manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    from sightline.m2a.decontaminate import contaminated_ids

    excluded = contaminated_ids(args.root)
    rows = read_jsonl(args.root / "conversations.jsonl")
    clean = [row for row in usable_records(rows) if row.get("id") not in excluded]
    result = manifest(args.root / "conversations.jsonl", seed=args.seed)
    result["excluded_contaminated"] = sum(1 for row in rows if row.get("id") in excluded)
    for name, part in splits(clean, seed=args.seed).items():
        write_jsonl(args.root / f"split_{name}.jsonl", part)
        result.setdefault("splits", {})[name] = len(part)
    (args.root / "manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("stage-images", help="rebuild an image cache from a committed manifest")
    p.add_argument("--manifest", type=Path, default=Path("experiments/m2a_iter20k/fetched.jsonl"))
    p.add_argument("--cache", type=Path, default=Path("artifacts/m2a_images"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_stage_images)

    p = sub.add_parser("index")
    p.add_argument("--annotations", required=True)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("filter")
    p.set_defaults(func=cmd_filter)

    p = sub.add_parser("fetch")
    p.add_argument("--cache", default="artifacts/m2a_images")
    p.add_argument("--workers", type=int, default=1, help="concurrent downloads")
    p.add_argument("--limit", type=int, default=0, help="keep only N images, sampled with --seed")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for both the --limit sample and the recorded order_seed",
    )
    p.add_argument(
        "--write-checksums",
        action="store_true",
        help="write expected_sha256 into fetched.jsonl so a later re-fetch can verify it",
    )
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("annotate")
    p.add_argument("--model", default=DEFAULT_ANNOTATOR)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="vLLM chat endpoint")
    p.add_argument(
        "--revision",
        required=True,
        help="pinned commit sha of the served model weights (DECISIONS 0046)",
    )
    p.add_argument(
        "--quantization",
        required=True,
        help="quantisation of the served weights, e.g. fp8; must be the real value",
    )
    p.add_argument(
        "--engine-version",
        required=True,
        help="exact version of the vLLM engine serving the model",
    )
    p.add_argument(
        "--chat-template-sha256",
        required=True,
        help="sha256 of the chat template the server applies, so generation is reproducible",
    )
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0, help="annotator seed recorded on each row")
    p.add_argument("--workers", type=int, default=1, help="concurrent annotation calls")
    p.add_argument("--limit", type=int, default=0, help="annotate at most N pending images")
    p.add_argument(
        "--empty-limit",
        type=int,
        default=10,
        help="stop after this many consecutive responses with no token usage (DECISIONS 0044)",
    )
    p.add_argument(
        "--wait-seconds",
        type=int,
        default=3600,
        help="seconds to wait after a 429 before resuming (DECISIONS 0045)",
    )
    p.add_argument(
        "--max-waits",
        type=int,
        default=120,
        help="maximum quota windows to wait before stopping (DECISIONS 0045)",
    )
    p.set_defaults(func=cmd_annotate)

    p = sub.add_parser("manifest")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("coco-counts", help="count turns from COCO instance labels (0076)")
    p.add_argument("--instances", required=True, help="COCO instances_train2017.json")
    p.add_argument("--files", nargs="+", default=["conversations.jsonl"])
    p.add_argument("--suffix", default="_coco")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_coco_counts)

    p = sub.add_parser("corpus-manifest", help="manifest over every corpus layer")
    p.set_defaults(func=cmd_corpus_manifest)

    args = parser.parse_args()
    args.seed = getattr(args, "seed", 0)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
