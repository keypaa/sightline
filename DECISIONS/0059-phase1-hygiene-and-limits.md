# DECISION-0059: Phase 1, hygiene, deletions and code limits

Date: 2026-12-07
Status: accepted
Phase: 1 of the restructuring plan approved by the owner on 2026-12-07 (branch `phase1-hygiene`)

## Context
The owner asked for a clean, reproducible and maintainable package. Phase 1
removes duplication and dead weight without changing behaviour. It also adds the
limits the owner set on 2026-12-07: at most 500 lines per file and McCabe
complexity at most 5.

## Decision
- **One Modal entry point.** `modal/run_tool.py` runs any `tools/<name>.py`, or
  `pytest`, on an A10G from a single image definition. Before this, 7 scripts
  carried their own copy of the image. Removed:
  - `modal/run_m1.py` (a subset of run_tool)
  - `modal/eval_recheck.py` (throwaway)
  - `modal/m1_train.py` (a duplicate trainer: seed 123, no run record, and
    checkpoints that `--resume` rejects)
  - `modal/bench_matmul.py`
  - `modal/conformance.py` (now `run_tool -- pytest -m slow tests/conformance/...`)
  - `modal/wp6_parity.py`
  - `modal/README.md`

  `modal/wp10_overfit.py` stays until Phase 3 replaces it with a runner config.
- **Finished one-off tools removed:** `tools/annotate_pilot.py`,
  `calibrate_bf16_tolerance.py`, `probe_features.py` (and its test) and
  `profile_m1.py` (superseded by `run_m1 --profile-step`).
- **Dead code removed:** `progress.stderr_printer`, `evaluate.mean_loss_gap`,
  `backbone.ReaderAdapter` and the `sightline/vision.py` protocol. Each had no
  caller outside its own definition and tests. [V: grep]
- **Markdown removed:** `KICKOFF_PROMPT.md`, `EXPERIMENTS.md` and `CHARTER.md`
  (the owner asked for these), plus `docs/m0-task-breakdown.md` (M0 is done) and
  the four finished `zenno/plans/`.
- **Rewritten:** `AGENTS.md`, `CLAUDE.md` and `README.md`. The
  `DECISIONS/README.md` index table is replaced by conventions; `ls` is the index.
- **`sightline.io`:** one `read_jsonl` and `write_jsonl` replaces 5 copies in
  M2a code.
- **pytest:** `pythonpath = ["src", "."]`, so plain `pytest` collects every test,
  including those that import `tools.`. [V: `pytest --collect-only`, no errors]
- **Lint scope:** `tools/` is now linted. `extract_k3_vision.py` and
  `make_palette.py` were reformatted with no change in logic. The 6 E731 errors
  in `test_evaluate.py` are fixed.
- **Bulk M2a data:** it is untracked (`git rm --cached`; the local files are
  kept) and ignored. `tools/build_m2a.py` rebuilds it. Older copies remain in
  history.
- **Limits:**
  - Ruff `C90` with `max-complexity = 5`. The 19 files with violations are listed
    as debt in `pyproject.toml` `per-file-ignores`.
  - `tests/unit/test_repo_limits.py` caps files at 500 lines, with a 4-file
    `LINE_DEBT` ratchet.
  - Both lists may only shrink. The vendored Kimi towers are exempt.
  - Phase 2 clears the training path (`run_m1.py`, `config.py`, `backbone.py`,
    `report_g1.py`, `m1_synthetic.py`, `test_train.py`). Phase 4 clears M2a.

## Where removed files live
Everything removed is at tag `pre-refactor` (commit 0c3444c). The DECISIONS
records and reports that cite those files stay unchanged, as history.

## Evidence
- Non-vendored Python went from 16,982 to 15,392 lines [V: `git ls-files | wc -l`]:

  | Area | Before | After |
  |---|---|---|
  | src | 4,826 | 4,787 |
  | tools | 3,926 | 3,164 |
  | modal | 1,148 | 397 |
  | tests | 7,082 | 7,044 |

- Markdown went from 7,745 to 5,442 lines. [V]
- `ruff check` and `ruff format --check` are clean over `src`, `tests`, `tools` and
  `modal`. [V]
- The tests for every touched module pass: `test_io`, `test_repo_limits`,
  `test_evaluate`, `test_progress`, `test_backbone` and the M2a suites (`verify`,
  `review`, `grounding`, `pilot`, `manifest`, `decontaminate`,
  `corpus_manifest`). [V]
- No-regression probe through `run_tool`: see "Regression probe" below.

## Regression probe
Command: `python3 modal/run_tool.py -- run_m1 --seed 0 --lr 3e-5 --micro-batch 8 --probe-steps 20`
on a Modal A10G, from commit 4fad691. Output: `experiments/phase1/regression_probe_final.txt`.
- Step-1 loss 21.232345581054688, bit-identical to the pre-refactor value. [V]
- Median step 6.389 s vs 6.276 s before: +1.8%, within the 3% bound. [V]
- Peak GPU memory 12,552 MB, unchanged. [V]
- An earlier 5-step probe through `run_tool` (`regression_probe_run_tool.txt`) also gave
  21.232345581054688 and 6.348 s. [V]
- Losses after step 1 differ between runs, as expected from the non-deterministic
  backward (DECISIONS/0058). [V]

## Open items
- [U] Whether `zenno/.initialized` and `zenno/config.json` should be committed or
  ignored. Owner: project owner.
