# 0108: Package 3 tests whether the data is M2a's cause; criteria frozen before any run

- **Date:** 2026-12-20
- **Status:** accepted (owner, 2026-12-20, plan approved). The criteria below are frozen before any run.
- **Work package:** Phase 9, package 3
- **Branch:** `phase9-replicate`

## Context
- **The ladder (0100–0107) cleared every recipe change from the working replication to M2a** [V]: reader size, letterbox 448, the template, M2a's optimiser, random init, `mlp2`.
- **What remains different from M2a:**
  - the data: 15,883 short-answer Q&A conversations instead of COCO captions;
  - M2a's offline feature cache.
- **M2a's `m2a_fmt` projector (0094) is rung 6's recipe on that data** [V, `configs/m2a_qwen3-4b_k26.json`, 0085, 0092, 0094]:
  - Qwen3-4B @ 1cfa9a72, K2.6 at letterbox 448, the template with an empty think block;
  - LR 1e-4, batch 32, warmup 50, wd 0.1, cosine to 0, bf16 autocast, 1,500 steps;
  - `mlp2` with a calibrated output scale.
  
  **It is rung 7, already trained.**
- **The template layout is the same** [V, `src/sightline/reader.py`]: the caption prompt (`user_content`) and M2a's first conversation turn (`conversation_text`) both put the placeholders before the question in one user turn. M2a's `answer_instruction` is empty. A unit test pins this.

## Decision: Part A, cross-evaluation, no training
Two projectors × two eval sets, all scored live through the online tower:
- **Projectors:**
  - r6 (`ladder/r6`, trained on captions);
  - `m2a_fmt` (`m2a_train/m2a_fmt/artifacts/seed0/projector.pt`, trained on Q&A).
  
  Both run under r6's config.
- **Caption set:** 0100's 79 images × 5 captions, scored by `tools/image_dependence.py`.
- **Q&A set:** all 1,986 conversations of `split_val_cap3`, scored by `tools/qa_dependence.py`:
  - **Conditions:** own; swapped (the cyclic next conversation's image, all 256 tokens); zeroed; no image (0 slots, which under the template is also text-only).
  - **CE:** over every answer token plus its end token, as in training (`Reader.conversation_ids`). Overall CE is one token mean; per-conversation means feed a bootstrap clustered by conversation (10,000 resamples, seed 0).
  - **Turn kinds:** colour ("What color…"), count ("How many…"), other. Reported per kind from per-turn NLL.

## Frozen criteria
1. **Cache and eval check (a gate on the method):**
   - `m2a_fmt`'s own-image token-mean CE on `val_cap3` lies within **0.722 ± 0.03** (0094's held-out image loss). 0094 averaged micro-batch means; the tolerance covers that difference.
   - **If it fails:** stop. The live features or this eval differ from what M2a trained and was measured on, and that is the finding.
2. **Rung 7 verdict:** 0100's rule, unchanged, for `m2a_fmt` on the caption set:
   - swapped − own lower bound ≥ +0.5;
   - zeroed − own and no image − own lower bounds ≥ +1.0.
3. **Reported, not gated:**
   - the Q&A table for both projectors;
   - the per-conversation paired difference in (swapped − own) between r6 and `m2a_fmt`, with a bootstrap CI;
   - the colour and count breakdown;
   - `m2a_fmt`'s demo captions.

## Reading, frozen with the rule
- **Rung 7 fails, and r6 shows the larger swap gap on the Q&A set:** the Q&A data is where vision is lost. Go to Part B.
- **Rung 7 fails, but r6 does not show the larger gap:** the data is implicated on captions only. Record it and plan again before Part B.
- **Rung 7 passes:** the data is not the cause on this measure. Stop and plan again.

## Part B, only if rung 7 fails (0100's stop rule; the owner chose to include it, 2026-12-20)
- **Run `qa_r0`:** the replication recipe (0096) trained on `train_cap3`, with only the data changed from r0:
  - Qwen3-8B, `kimi_mlp` with the 8B init, markers, Kimi's navit resize;
  - LR 3e-4, batch 16, cosine to 10 %, 1,500 steps, no autocast.
- **Code it needs:**
  - a marker layout for conversations;
  - ragged counts through the feature cache;
  - `in_patch_limit` in the cache key.
  
  Its design and tests are recorded in 0110 before it runs.
- **Evaluated** as in Part A, under 0100's rule on the caption set.

## Records
- **0109:** Part A's result.
- **0110:** Part B, if it is reached.
