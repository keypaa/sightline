# DECISION-0056: M1 learning-rate sweep at the true LR

Date: 2026-12-06
Status: accepted (criterion frozen before the runs, applied after)
Work package: M1 fix (branch `m1-lr-controls-fix`)

## Context
DECISIONS/0055 found that every earlier M1 run trained at `base_lr**2`, so the
old sweep and the "1e-3" choice say nothing about the true LR. [V] This entry
freezes how the new LR is chosen, before the sweep runs.

## Sweep
- LRs: 1e-5, 3e-5, 1e-4, 3e-4, 1e-3.
- Seed 0, 200 steps, micro-batch 8, warmup 50 (the runner's fixed value),
  `--track-grad-norm`. Everything else at the `tools/run_m1.py` defaults.
- Each LR runs as its own Modal A10G call through `modal/run_m1.py` with
  `--lr-sweep <lr>`, so the five run in parallel through one code path.

## Selection rule (frozen before the first run)
1. Reject an LR if any logged loss is non-finite or its mean loss over the last
   25 steps (`mean_loss_last_window`) is above 1.0.
2. Among the rest, take the LR with the lowest `mean_loss_last_window`.
3. If a smaller LR has `mean_loss_last_window` within 1.5x of that value, take
   the smallest such LR instead (prefer stability at near-equal loss).
4. If every LR is rejected, stop and ask the owner; do not widen the grid silently.

Limitation [I]: this rule uses training loss only, so it cannot tell memorising
from generalising. The chosen LR is confirmed by the seed-0 full run's
`--eval-only` before seeds 1 and 2 train.

## Result
Five Modal A10G runs at commit `feee44c` (plus this file), about 27 min each.
Output in `experiments/m1_lr_sweep/lr_<lr>.txt`. The container run records were
not kept, so these rows are a selection input, not a reportable result. [V]

| LR    | final loss | mean last 25 | mean grad norm | max grad norm |
|-------|-----------|--------------|----------------|---------------|
| 1e-5  | 3.39e-4   | 3.23e-4      | 9.58e-2        | 0.217         |
| 3e-5  | 8.28e-5   | 1.03e-4      | 1.70e-2        | 0.029         |
| 1e-4  | 2.03e-4   | 2.52e-4      | 1.94e-2        | 0.036         |
| 3e-4  | 6.34e-4   | 8.10e-4      | 5.23e-2        | 0.266         |
| 1e-3  | 1.82e-4   | 1.98e-4      | 2.22e-3        | 0.005         |

Applying the rule: no LR is rejected (all finite, all below 1.0). The lowest
mean is 3e-5 (1.03e-4). The only smaller LR, 1e-5, is 3.1x higher, outside 1.5x.
**Chosen M1 LR: 3e-5.** [V]

Caveat [I]: every LR reaches a training loss near 1e-4 within 200 steps, so the
spread is small and the rule separates them weakly. The held-out `--eval-only`
on the seed-0 full run is the real check; if it fails G1 at 3e-5, that is
recorded and the owner decides the next LR rather than this rule.

## Open items
- Closed: the M1 LR is 3e-5 (above).
- [U] Whether 3e-5 generalises on held-out data. Owner: implementation agent.
  Closing step: seed-0 run at `--lr 3e-5 --max-steps 2048`, then `--eval-only`.
