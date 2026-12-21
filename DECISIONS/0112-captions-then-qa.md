# 0112: Captions first, then Q&A: rung 6 continued on M2a's data; criteria frozen before the run

- **Date:** 2026-12-21
- **Status:** accepted (owner, 2026-12-21, plan approved). Frozen before the run.
- **Work package:** Phase 9, package 4
- **Branch:** `phase9-replicate`

## Context
- **0111:** each projector learned only its own objective.
  - Rung 6 (captions) changes its colour pick with the image 64 % of the time, without finding the right colour: +0.009 [−0.013, +0.030].
  - `m2a_fmt` (Q&A from a random init) mostly answers from the question and gains a small +0.046 [+0.026, +0.067] from the true image.
- **The owner chose (2026-12-21)** to test the usual two-stage recipe: captions first, then Q&A.
- **Stage 1 is rung 6, already trained** (0107, `ladder/r6`).

## Decision
- **Run `capqa`, seed 0:** rung 6's ladder overrides, plus:
  - `data.name=m2a_coco`, `data.root=experiments/m2a_iter20k`, `data.split=train_cap3`;
  - `projector.start_from=artifacts/crosseval_r6/seed0/projector.pt`, `projector.calibrate_output_scale=false`.
- **One variable against `m2a_fmt`** [V, resolved configs diffed 2026-12-21]:
  - Those overrides, without `start_from`, resolve to `configs/m2a_qwen3-4b_k26.json` at LR 1e-4 in every field but the unused `sweep_lrs`. That is `m2a_fmt`'s run (0092, 0094).
  - Same data and order (seed 0).
  - Same optimiser: LR 1e-4, batch 32, warmup 50, wd 0.1, cosine to 0, bf16 autocast, 1,500 steps.
  - **The only difference:** `capqa` starts from rung 6's weights and output scale instead of a random init with a calibrated scale.
- **The optimizer starts fresh.** Only the projector's state carries over.
- **`ProjectorConfig.start_from`** names a trained checkpoint whose `projector` state is loaded strictly, output scale included. It requires `calibrate_output_scale=false`, so the carried scale is never overwritten.
- **The feature cache** is built on the box from the online tower. 0109 showed the cache reproduces the live tower.
- **Route:**
  - `STAGE=capqa bash replicate.sh` (train; resumes from the bucket);
  - then `STAGE=crossindist PROJ=capqa` and `STAGE=crosseval PROJ=capqa`;
  - outputs to `hf://buckets/keypa/sightline-runs/capqa/` and `crosseval/`.

## Frozen criteria
- **Primary, on 0088's colour items** (test split, format-free; `tools/g2_blink.py --instrument coco_test`):
  - (a) `capqa`'s image − best control has a lower bound above 0 (0088's rule);
  - (b) per item, the paired image-condition accuracy, `capqa` minus `m2a_fmt` (0111's `items.jsonl`), bootstrapped by conversation (10,000, seed 0), has a lower bound above 0.
- **Reading:**

| (a) | (b) | Reading | Next |
|---|---|---|---|
| holds | holds | Caption alignment first gives more grounded answers than Q&A alone. | Two-stage becomes the baseline; plan seeds 1–2 and G2. |
| holds | fails | Captions first gives no gain over Q&A alone. | Re-plan (Part B or the data). |
| fails | — | Stage 2 leaves no grounded colour content. | Re-plan. |

- **Reported, not gated:**
  - counts, with the same statistic;
  - the Q&A swap gap on `val_cap3` (`tools/qa_dependence.py`), and per conversation, the paired difference against `m2a_fmt`'s +0.043 (0109);
  - the caption set under 0100's rule: does Q&A training erase rung 6's caption vision (+1.25)?
  - the training curve against `m2a_fmt` (0094: final 0.711, last-25 0.733);
  - demo captions.

## Open items
- **[U] Free disk on the new box** for the `train_cap3` feature cache (about 37 GB [I], 0083). Closing step: the cache build in `STAGE=capqa`.
- **0113:** the result.
