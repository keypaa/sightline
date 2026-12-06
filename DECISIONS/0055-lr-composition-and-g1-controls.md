# DECISION-0055: Squared learning rate and two broken G1 controls

Date: 2026-12-06
Status: accepted
Work package: M1 fix (branch `m1-lr-controls-fix`)

## Context
A repository audit on 2026-12-06 found three defects that affect the G0 sign-off
(DECISIONS/0027) and the G1 sign-off (DECISIONS/0039):

1. **The learning rate was squared.** `Trainer` built
   `LambdaLR(optimizer, lambda s: warmup_cosine_lr(s, ..., base_lr))`. `LambdaLR`
   sets `lr = base_lr * lambda(s)`, and `warmup_cosine_lr` already returns
   `base_lr * schedule`, so the applied LR was `base_lr**2 * schedule`. A run at
   `--lr 1e-3` peaked at about 1e-6. Every Trainer user was affected:
   `tools/run_m1.py`, `tools/profile_m1.py`, `modal/m1_train.py` and
   `modal/wp10_overfit.py` (the G0 overfit). `tests/unit/test_scheduler.py` tested
   the function alone, so the composition was never checked.
2. **The no-tokens control could never succeed.** `run_m1.evaluate` called
   `model.generate(input_ids=...)`, which returns the prompt plus the answer, and
   decoded all of it. The parsed string never equals a one-word label, so the
   control was 0 whatever the model did.
3. **The mismatched control used nearly the same image every time.** Each example
   took the first example in its task (list order) with a different answer, so
   almost every example was paired with one image.

## Options considered
1. Fix within the frozen DECISIONS/0032 definition (blank, mismatched, no-tokens),
   keeping the thresholds and the condition list.
2. Also add the shuffled and swapped controls that AGENTS.md requires, which would
   supersede 0032.

## Decision
Option 1, chosen by the owner on 2026-12-06.

- **LR:** the lambda now returns the schedule multiplier,
  `warmup_cosine_lr(s, max_steps, warmup_steps, 1.0)`. Checkpoints carry
  `lr_schedule: "multiplier"`, and `Trainer.load_state_dict` refuses a checkpoint
  without it. A resume from a pre-fix checkpoint would otherwise jump its LR about
  1000x without warning. `--eval-only` loads only the projector, so old
  checkpoints can still be evaluated.
- **No-tokens:** the new `run_m1.generate_text_answer` uses `generate_new_tokens`,
  the path `generate_answer` already used, so only new tokens are decoded.
- **Mismatched:** the new `run_m1.mismatched_partners` shuffles each task with
  `random.Random(seed)`. Each example takes the next example in that order whose
  answer differs, and is its own partner only when no other answer exists. The seed
  is the run's seed (0, 1 or 2) and is recorded as `mismatched_partner_seed`.

Unchanged: the G1 thresholds, `g1_report`, `g1_pass` and `chance_rates`.

## Evidence
- The fix is in commit `1999de1` on `m1-lr-controls-fix`. [V]
- Before the fix, the new test
  `test_optimizer_lr_follows_the_schedule_not_its_square` failed with
  `1.0e-07 == 1.0e-04` at step 0 (base 1e-3, warmup 10). [V]
- After the fix, the optimizer LR for `--lr 1e-3`, warmup 50, 2048 steps (printed
  in-process): step 0 2.0e-05, step 49 1.0e-03, step 50 1.0e-03, step 1024
  5.196e-04, step 2047 6.2e-10. [V]
- `no_tokens` was exactly 0.0 for every task in
  `experiments/m1b_train/seed*/metrics.jsonl`. [V]
- The new tests failed before the fix and pass after it. These six files pass
  (54 tests): `test_scheduler.py`, `test_train.py`, `test_run_m1_eval.py`,
  `test_run_m1_visual.py`, `test_evaluate_stats.py`, `test_report_g1.py`. [V]
- Modal A10G smoke run: see "Smoke run" below. [V]

## Smoke run (a check of the fix, not a G1 result)
Command:
`python3 modal/run_m1.py -- --seed 0 --max-steps 150 --lr 1e-4 --micro-batch 8 --log-every 10 --track-grad-norm --eval-limit 96`

- Run on a Modal A10G at commit `1999de1`. 8.23 s/step, 20.6 min of training,
  18.6 GB peak GPU memory. The full stdout is in
  `experiments/m1_fix_smoke/stdout.txt`. The container's run record was not kept,
  so this is a check, not a result. [V]
- Loss: 11.58 at step 10, 0.0968 at step 90, 0.0008 at step 150. Gradient norm
  went from 875 to 0.10. The pre-fix seed-0 run needed 300 steps at nominal 1e-3
  to reach a single-step 0.023 (findings.md). [V]
- On 96 test examples, about 32 per task. Exact-match accuracy and controls:

  | Task  | Correct | Blank | Mismatched | No-tokens |
  |-------|---------|-------|------------|-----------|
  | Color | 1.000   | 0.000 | 0.000      | 0.000     |
  | Shape | 0.8125  | 0.344 | 0.0625     | 0.000     |
  | Count | 0.471   | 0.000 | 0.147      | 0.000     |

  `g1_pass` is true on this subset. [V]
- The mismatched control is now non-zero (shape 0.0625, count 0.147), as expected
  once partners vary. [V]
- The blank shape control at 0.344 sits above shape chance (0.25) but inside its
  Wilson interval. [V]
- No-tokens is still 0.0, now from a corrected path (the unit test proves only
  new tokens are decoded). [I] The text-only reader probably answers in a
  sentence, which the exact parser rejects. Not verified. [U]

## Consequences
- **The G0 (0027) and G1 (0039) sign-offs are suspended.** Both rest on training
  at the squared LR, and G1 also rests on two broken controls. They count again
  only after the re-runs below pass under the frozen thresholds.
- **LR conclusions are unreliable.** That covers the `zenno/memory/findings.md`
  entries "converges at 1e-3, not 3e-4" and "colour and shape generalise at LR
  1e-3", the LR sweep, and the micro-batch decisions 0033/0034. Those runs trained
  at about 1e-6 and 9e-8 peak.
- Re-run order (each step frozen in DECISIONS before it starts):
  1. LR sweep at true LRs, for example `--lr-sweep 1e-5,3e-5,1e-4,3e-4,1e-3`.
  2. Freeze the chosen LR.
  3. Retrain the three seeds, run `--eval-only`, then `tools/g1_report.py`.
  4. Re-run the WP10 overfit for G0.

## NOTES (audit items outside this work package, not fixed here)
- `tools/run_m1.py` never calls `freeze()`, so reader weight gradients are
  computed every step (the weights do not change). The frozen-hash check before
  and after training does not run in the training path.
- `build_record` records default config values (lr 3e-4, micro-batch 8),
  `gpu_hours` 0.0, and "sdpa" while the encoder runs "eager". Fixed in
  DECISIONS/0057.
- `--eval-only` calibrates `output_scale` before loading the checkpoint, and the
  warning says 1.0.
- `modal/m1_train.py` and `modal/wp10_overfit.py` seed the projector init with
  123 and ignore `--seed`.
- Evaluation runs the projector in fp32 while training uses bf16 autocast.
- `tools/profile_m1.py` profiles a quarter of a training step.

## Open items
- [U] Why no-tokens scores 0.0 after the fix. Owner: implementation agent. Closing
  step: print 20 no-tokens generations with `--debug-generations` on the re-run.
- [U] AGENTS.md requires blank, shuffled and swapped controls; DECISIONS/0032 uses
  blank, mismatched and no-tokens. Owner: project owner. Closing step: a DECISIONS
  entry before G2.
- [U] The true LR for M1. Owner: implementation agent. Closing step: the re-run
  sweep, then a DECISIONS entry freezing the LR.
- [U] Whether G0 still passes at the true LR. Owner: implementation agent. Closing
  step: `python3 modal/wp10_overfit.py --seed 0` and a DECISIONS entry.
