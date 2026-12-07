# 0063: Phase 4, M2a cleanup: three bugs fixed, two transports, the 0049 gate restored, no code debt

- **Date:** 2026-12-07
- **Status:** accepted
- **Branch:** `phase4-m2a`

## Decision

### Three confirmed bugs, each fixed test-first [V]
1. **Human review never counted.** The review page exported `"right"`/`"wrong"`, but the gate counted `"verifiers_right"`, so human agreement was always 0.
   - Fix: one vocabulary, `REVIEW_RIGHT`/`REVIEW_WRONG` in `sightline.m2a.gate`, with a shared `human_agreement`.
   - In the same flow:
     - the page keys decisions on `claim_id` rather than `image_id:turn`, which a real claim and its planted twin share (the local-storage key is bumped to v2);
     - `merge_decisions` keeps one row per claim, and a changed decision replaces the old one instead of counting twice;
     - the tool builds cards from `--verdicts` (verdict rows) by default; `--claims` was the wrong file;
     - the review strata now follow 0049 item 10: disagreement, all-true, all-false. Before, "agree_false" selected can't-tell rows, and every row with a false verdict counted as disagreement.
2. **Evidence text flipped verdicts.** `judge_verdict` searched the whole reply for "false". The verdict now comes from the first line only; a first line naming both values, or neither, is can't-tell. Repro: "true\nRed, and the object is not false-coloured" returned false; it now returns true.
3. **`decontamination.jsonl` was never read.** The stage order is now decontaminate, then manifest.
   - `manifest` refuses to run without `decontamination_report.json`.
   - It excludes every flagged image from all splits and records `excluded_contaminated`.
   - Corpus files are still never edited, so the 0047 contract holds.

### Transports: three CLI and HTTP call paths become two
- **`sightline.m2a.transport.CliCaller`:** the program follows the model's provider; a `kilo/...` model runs through kilo, any other through opencode. Only opencode gets `--archived`; kilo has no such flag (`kilo run --help`, kilo 7.8.43) [V].
  - A timeout, a missing binary or an empty reply now raises `TransportError`, so the guard sees it. This also fixes the verifier-timeout crash, where the exception escaped the breaker.
- **`local_transport.LocalVLLM`** (HTTP) is unchanged in behaviour.
- `verifier_transport.py` and `cli_call` are deleted.

### The gate back at DECISIONS/0049 (owner decision, 2026-12-07: two verifiers)
- `VERIFIERS = ("opencode/hy4-flash-free", "kilo/particle-ai/particle-1:free")` (0049 item 3).
- The contradicted-rate bound is the 97.5th percentile of a cluster bootstrap by image: 10,000 resamples, seed 0 (0049 item 9). The per-claim Wilson bound is still reported beside it, as `contradiction_rate_wilson_upper_95`, for context only.
  - On a synthetic set where whole images are either contradicted or clean, the bootstrap bound is wider than Wilson, as it should be [V, `test_m2a_gate.py`].
- **The existing verdicts (0052, hy4 only) do not count toward the gate.** The judge sample is re-judged with both verifiers before the gate is read. That is an owner run on the free tiers.
- The `judge` summary now covers every verdict on file for the requested claims, not only this invocation's calls. Its `n_unjudged` counts a claim as judged only once every verifier has answered.

### Structure and deletions
- `verify.py` (1,000 lines) is split into:
  - `claims.py` (extraction, classification, planted errors);
  - `judge.py` (verdict parsing, verifier and blind calls);
  - `gate.py` (thresholds, summaries, bootstrap);
  - a thin CLI in `verify.py`, with the same commands (`python -m sightline.m2a.verify ...`).

  The tests are split the same way; all 50 are kept.
- **Deleted:**
  - `tools/m2a_grounding.py`: the attribute map was retired as an invalid instrument by 0049 item 1;
  - `tools/m2a_annotator_pilot.py`: the pilot is finished (0040, 0050, 0051) and its grounded rate was the retired bar;
  - their tests, and the orphaned `answer_forms` and `NUMBER_WORDS`.
- **Code debt is zero.** Every non-vendored file is at most 500 lines with McCabe complexity at most 5. The `pyproject.toml` per-file ignores and `LINE_DEBT` are gone.

## Evidence
- **No regression on real data** [V]: `extract` and `plant` on the 20k conversations (`experiments/m2a_iter20k/conversations.jsonl`) give identical rows on `main` (e80a021) and on this branch, ignoring the timestamp: 45,699 claims and 38,888 planted claims. This covers the rewritten `classify_claim`.
- **Tests:** every M2a test passes except `test_no_kilo_rows_remain_in_the_20k_tree`. That test is unchanged on this branch; it fails because this machine's untracked 20k tree has no `fetched.jsonl` [V]. `ruff check` and `ruff format --check` are clean; `test_repo_limits.py` passes.
- No `verdicts.jsonl` exists on this machine, so the old and new gate numbers on the 0052 verdicts are not compared here [U]. They no longer gate anything (above).

## Live verifier calls (2026-12-07, owner's OK) [V]
- Test claim: COCO 000000506045, "White (refrigerator)", plus a planted twin, "Red (refrigerator)".
- **opencode/hy4-flash-free:** emits `step_start`, `text` and `step_finish` events, exit 0. It answered `true` for the real claim ("white exterior doors and interior shelves") and `false` for the planted one ("white, not red").
- **kilo** exposed one bug, now fixed:
  - its `--file` takes every value after it, so the trailing prompt was read as a second file ("File not found: You are checking…");
  - `CliCaller` now puts the prompt before `--file` for both programs;
  - a test pins the order, and opencode was re-run live with the new order.

## Open items
- **[U] Particle-1 through kilo is not reachable from this machine.** `kilo auth list` shows 0 credentials, and `kilo run` answers "Model not found: kilo/particle-ai/particle-1:free".
  - Owner: project owner.
  - Closing step: sign in to kilo (`kilo auth login`), then find the model id with `kilo models | grep -i particle`. If it differs from 0049's `kilo/particle-ai/particle-1:free`, the id change goes in a new record. Then one live call, before the re-judge.

## NOTES (out of scope)
- COCO images are fetched over plain http (`build_m2a.py`), and `images.py` writes straight to the final path, not via a temporary file.
- With an empty `image_path`, verification runs text-only without a flag on the verdict. There are 0 cases in the current claims [V].
- The parallel `judge` path (`--workers > 1`) has no consecutive-failure breaker. Failures are now error rows, not crashes.
- `manifest.json`'s counts (`n_conversations`, the token projection) describe the input file, before contaminated images are excluded. `excluded_contaminated` and the split sizes give the post-exclusion numbers.
