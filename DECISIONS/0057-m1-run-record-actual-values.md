# DECISION-0057: The M1 run record holds the values the run used

Date: 2026-12-06
Status: accepted
Work package: M1 fix (branch `m1-lr-controls-fix`)

## Context
DECISIONS/0055 (NOTES) found that `tools/run_m1.py` wrote `run.json` from the
`Config()` defaults. [V] A run at `--lr 3e-5 --micro-batch 16` would have been
recorded as lr 3e-4, micro-batch 8, seeds [0, 1, 2]. Other problems:
- `gpu_hours` was always 0.0.
- The record named only the reader's attention backend ("sdpa"), while the
  encoder runs "eager".
- The runtime section hard-coded 2048 and 4096 while claiming
  `derived_at_runtime: true`.
- The step metric `lr` held the base LR, not the LR applied at that step.

## Decision
- `run_config(args, ...)` builds the record's config. It starts from the defaults
  and overwrites them with what ran:
  - `seeds` becomes `[args.seed]`.
  - `lr` comes from `args.lr`, or is the list of sweep values for `--lr-sweep`.
  - `micro_batch` and `max_steps` come from the CLI.
  - `global_batch` is micro-batch times micro-batches per step.
  - Warmup, weight decay, betas and grad clip come from `TRAIN_HPARAMS`, the
    same dict the Trainer is built from.
  - The full CLI is stored under `run_args`.
- The reader's attention backend is read from
  `model.config._attn_implementation`. The encoder's is recorded as
  `encoder_attention_backend`.
- `runtime_facts` reads its widths from the loaded model and projector.
- `RunRecord` fixes `created_utc` when it is built. Training runs rewrite
  `run.json` at the end with `gpu_hours` = wall time / 3600 (one GPU), sweeps
  with the sum of their sweep points, and probes with their elapsed time.
- The Trainer's step info now carries `lr`, the LR applied to that update. The
  `m1b_step` metric records `base_lr` and `lr_applied` and no longer has `lr`.
  No consumer read the old field. [V: grep over tools, src, modal]
- `--eval-only` records its outcome as "M1b: G1 evaluation only".

## Evidence
- 7 new tests failed before the change and pass after it [V]:
  - `tests/unit/test_run_m1_record.py`: 4 tests.
  - `tests/unit/test_record.py`: 2 tests.
  - `tests/unit/test_train.py::test_on_step_reports_the_lr_applied_at_that_step`.
- These files pass: `test_run_m1_record`, `test_record`, `test_train`,
  `test_run_m1_eval`, `test_run_m1_visual`, `test_scheduler`, `test_report_g1`.
  [V]
- Ruff check and format are clean on the changed files. [V] `ruff check src tests`
  still reports 6 E731 errors in `tests/unit/test_evaluate.py`. They are
  pre-existing and untouched by this change.

## NOTES (outside this change)
- `modal/m1_train.py` and `modal/wp10_overfit.py` build their own records and
  were not changed.
- `make_trainer` still hard-codes `Projector(input_width=4096, reader_width=2048)`.
  AGENTS.md wants these derived from config; the record now shows the real values.
- 6 pre-existing E731 lint errors in `tests/unit/test_evaluate.py`.
