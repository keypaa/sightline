# 0085: M2a seed 0 trained for 1,500 steps at LR 1e-4; the training loss plateaus near 0.74

- **Date:** 2026-12-18
- **Status:** accepted (owner, 2026-12-18)
- **Work package:** Phase 8, package 1 (training)
- **Branch:** `phase7-m2a`

## Context
- **The run** follows 0083 at 0084's LR, on the RTX box:
  - `STAGE=train LR=1e-4 bash train.sh`, 2026-12-18 16:14–16:39 UTC;
  - commit f43b3bc, config `configs/m2a_qwen3-4b_k26.json`, `training.lr=1e-4`.
- **Reader and tower:** Qwen3-4B `1cfa9a72…` with K2.6 `7eb5002f…`; mlp2 projector (4,608 → 4,608 → 2,560), 256 visual tokens per image.
- **Training:** global batch 32 (4 micro-batches of 8), 1,500 steps, about 3 epochs of the 15,883 cap-3 conversations.

## Result
Run record [V, `hf://buckets/keypa/sightline-runs/m2a_train/experiments/seed0/run.json`]:
- the frozen-module hash check passed (398 tensors);
- 0.4171 GPU-hours, median 0.982 s per step.
- **Losses:** final 0.722; last-25 mean 0.743. Mean grad norm 0.76, max 0.92 (clipping at 1.0 was never hit in the last window).

**Logged loss by stage of the run** (every 10th step, from `experiments/logs/train_20261218T161413Z.log`):

| Steps | Mean | Min | Max |
|---|---|---|---|
| 1–250 | 1.733 | 0.703 | 7.821 |
| 251–500 | 0.812 | 0.623 | 0.935 |
| 501–750 | 0.770 | 0.597 | 1.001 |
| 751–1000 | 0.771 | 0.645 | 0.931 |
| 1001–1250 | 0.749 | 0.586 | 0.999 |
| 1251–1500 | 0.722 | 0.608 | 0.885 |

**Projector:** `m2a_train/artifacts/seed0/projector.pt`, SHA-256 `fa9e801e…85b8`, 396,580,471 bytes. It includes the optimizer state, for resuming. It is not in git.

## Decision
- **The run meets 0083's acceptance:** 1,500 steps, finite losses, a run record.
- **It is the seed-0 projector for the G2 evaluation** (Phase 8, package 2). Seeds 1 and 2 wait on that result.

## Evidence
- **[V] The loss falls fast, then flattens:** under 0.85 by step 300, and about 0.05 lower over the last 1,000 steps.
- **[I] G2's "loss of the order of 0.2" is far from met by training loss.** It is read with the evaluation, as 0083 says. The absolute value isn't comparable to Baseten's:
  - the answers here are very short (0071 NOTES: median 6 characters), so each answer's first token, the uncertain one, dominates the mean;
  - only the projector trains.
- **[U] Whether the plateau reflects image use.** The evaluation's no-image control on the same answers settles it: the loss with the image against the loss with it removed.

## Open items
- **[U] Vision-minus-blind on G2's likelihood-scored evaluation.** Closing step: Phase 8, package 2.

## NOTES
- **`dirty: true`** in this run record has the same cause as in 0084's NOTES: untracked data files on the box.
