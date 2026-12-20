# 0107: Ladder rung 6 (`mlp2`) keeps vision; the ladder is complete

- **Date:** 2026-12-20
- **Status:** accepted (result against the rule frozen in 0100)
- **Work package:** Phase 9, package 2
- **Branch:** `phase9-replicate`; trained at `fc730d0`, evaluated at `f5a94f6` (the dtype fix, 0106)

## Runs [V, the box's output and `hf://buckets/keypa/sightline-runs/ladder/r6/`]
- **The change:** rung 5 plus M2a's projector: `mlp2` (LayerNorm(4608) → fc1 → GELU → fc2), random init, with a calibrated output scale (0.110016).
- **Train:** 1,500 steps at 1.548 s per step, batch 32.
  - Final loss 2.048; **mean over the last window 2.195** (r5: 1.938).
  - Gradient norm mean 2.789, max 3.679 (r5: 2.454 and 2.792).
- **Eval:** the 79 fixed images at 256 tokens, in the template format. The first attempt crashed on a dtype mismatch, before scoring anything (0106).

## Result

| Condition | Gate-32 CE | 79 × 5: mean CE | − own [95 % CI] | r5 (0105): − own |
|---|---|---|---|---|
| own | 2.263 | 2.221 | — | — |
| swapped | 3.433 | 3.473 | +1.251 [+1.155, +1.345] | +1.558 |
| zeroed | 8.556 | 8.768 | +6.547 [+6.375, +6.721] | +6.785 |
| no image | 8.885 | 9.001 | +6.779 [+6.606, +6.951] | +7.018 |
| text-only | 8.885 | 9.001 | +6.779 [+6.606, +6.951] | +7.018 |
| untrained init | 8.906 | 9.108 | +6.886 [+6.686, +7.084] | +6.352 |

- **The 0100 rule holds:**
  - swapped lower bound +1.155 ≥ +0.5;
  - zeroed +6.375 ≥ +1.0;
  - no image +6.606 ≥ +1.0.
  **Rung 6 keeps vision.**
- **The "untrained init" row is not an untrained `mlp2`** [V, `tools/image_dependence.py` builds it as `KimiProjector`]. For r6 it is a random `kimi_mlp`, so it does not compare like for like. It is reported only, and the rule does not use it.
- **`mlp2` is weaker than `kimi_mlp` under the same recipe** [V]:
  - own CE is 0.24 nats worse (2.221 vs 1.983);
  - the swap costs 0.31 nats less (+1.25 vs +1.56);
  - the demo captions lose detail and make errors: flickr_1 (people on a tower) became "A plane is flying over a city skyline."
  
  The reader still clearly uses the image; it just learns less from it in 1,500 steps.

## The ladder, complete (0101–0107)

| Rung | Cumulative change | Own CE | Swapped − own [95 % CI] |
|---|---|---|---|
| r0 | replication, Qwen3-8B (0098) | 1.893 | +1.542 [+1.453, +1.630] |
| r1 | Qwen3-4B + its own init | 2.013 | +1.510 [+1.415, +1.602] |
| r2 | letterbox 448 | 1.990 | +1.531 [+1.436, +1.623] |
| r3 | reader's chat template | 2.010 | +1.537 [+1.448, +1.623] |
| r4 | M2a's optimiser | 1.984 | +1.484 [+1.397, +1.570] |
| r5 | random init | 1.983 | +1.558 [+1.466, +1.648] |
| r6 | `mlp2` + output scale | 2.221 | +1.251 [+1.155, +1.345] |

## What it settles
- **No single recipe change from the replication to M2a removes vision.** The reader size, image preprocessing, prompt format, optimiser, init and projector each leave a large, clean image dependence on COCO captions.
- **`mlp2` costs some efficiency, but it is not the failure** [I]. It may still matter more under a harder objective.
- **What remains different from M2a** [I, from the 0100 plan]:
  - the training data and its objective (COCO captions vs our Q&A, balanced given the question text);
  - the offline feature cache M2a trains from (the tower output should be identical, but that is unverified here [U]);
  - the eval itself: the 0087 and 0094 measures on Q&A, against this caption CE.

## Next
- **Package 3 (data).** It needs its own plan, approved in plan mode before any edit, because it changes what the eval measures. Its first question: does r6's recipe lose vision when trained on M2a's Q&A data, and, measured on M2a's own eval, does a caption-trained r6 show vision?
