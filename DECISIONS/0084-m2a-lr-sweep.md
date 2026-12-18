# 0084: The M2a LR sweep picks 1e-4 under 0083's frozen rule

- **Date:** 2026-12-18
- **Status:** accepted (the rule was frozen in 0083 before the sweep; applied here as written)
- **Work package:** Phase 8, package 1 (training)
- **Branch:** `phase7-m2a`

## Context
- **The smoke probe passed** on the RTX box (2026-12-18 15:45 UTC) [V, `hf://buckets/keypa/sightline-runs/m2a_train/experiments/probe/micro8/`]:
  - 20 timed steps on 64 conversations; loss 9.61 → 5.94; all finite;
  - median 0.98 s per step at global batch 32;
  - peak GPU memory 22.1 GB, RSS 6.3 GB, 0.0098 GPU-hours.
  - K2.6 came through `vision.tower_weights`' hash-checked hub fallback, and Qwen3-4B at the pinned revision.
- **The sweep** ran 15:47–16:09 UTC [V, `m2a_train/experiments/sweep/seed0/`, commit f43b3bc, 0.2229 GPU-hours]:
  - seed 0, 200 steps per LR, global batch 32, micro-batch 8, warmup 50, training loss only;
  - it built the `train_cap3` feature cache, all 15,886 images present.

## Result
| LR | Last-25 mean loss | Final loss | Mean grad norm | Median step (s) |
|---|---|---|---|---|
| 1e-5 | 1.709 | 1.684 | 32.6 | 1.04 |
| 3e-5 | 1.025 | 0.973 | 13.3 | 0.98 |
| 1e-4 | **0.864** | 0.859 | 1.70 | 0.97 |
| 3e-4 | 0.826 | 0.817 | 0.60 | 0.98 |

## Decision
0083's rule, step by step:
1. **Rejected:** 1e-5 (1.709) and 3e-5 (1.025), whose last-25 mean is above 1.0. No logged value is non-finite.
2. **Lowest last-25 mean:** 3e-4 (0.826).
3. **A smaller LR within 1.5× of it** (≤ 1.239): 1e-4 (0.864). The rule prefers it.

**The full run uses LR 1e-4,** seed 0, 1,500 steps (0083):

```bash
STAGE=train LR=1e-4 bash train.sh
```

## Evidence
- **[V]** The values above come from the sweep's `metrics.jsonl` event `m1b_lr_sweep`. Per-step losses aren't logged (`log_every: 0`), so "non-finite" was checked on the recorded summaries and on the sweep log, which has no NaN or inf.
- **[I]** At 200 steps (about 0.4 epoch), the two larger LRs are still falling. The full run's curve shows where 1e-4 ends up.

## Open items
- **[U] The full run.** Closing step: its run record and loss curve, recorded in the next record.

## NOTES
- **Every box run record says `dirty: true`** although the commit is the pushed f43b3bc. `record.git_state` counts untracked files (`git status --porcelain`), and the box script downloads `experiments/m2a_iter20k/split_*_cap3.jsonl` and writes `experiments/m2a/`, neither of which is ignored [I]. That is a record-keeping fix (ignore untracked files, or ignore those paths), to be made in its own change, not during this run.
