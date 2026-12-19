# 0101: Ladder rung 1 (Qwen3-4B) keeps vision

- **Date:** 2026-12-19
- **Status:** accepted (result against the rule frozen in 0100)
- **Work package:** Phase 9, package 2
- **Branch:** `phase9-replicate`, commit `fc730d0`

## Runs [V, the box's output and `hf://buckets/keypa/sightline-runs/ladder/`]
- **Init** (`STAGE=init RUNG=1`): Kimi → `Qwen/Qwen3-4B@1cfa9a72…`, saved to `ladder/init_qwen3-4b/` (SHA-256 `39f3a89a…08f3d`, 66,079,720 bytes). No gate (0100).

  | Kimi → | Shared tokens | Relative MSE | Mean cosine |
  |---|---|---|---|
  | Qwen3-8B (0097) | 95,367 | 0.781 | 0.463 |
  | Qwen3-4B | 95,367 | 0.650 | 0.593 |

  The 4B fit is closer [V]. Why is [U]; one candidate is that Qwen3-4B ties its input and output embeddings [I].
- **Train:** 1,500 steps at 0.821 s per step, about 21 minutes. Final loss 2.150; mean over the last window 1.976; gradient norm mean 0.698, max 0.890. r0 had 1.872.
- **Eval:** the 79 fixed images, 280 tokens each.

## Result

| Condition | Gate-32 CE | 79 × 5: mean CE | − own [95 % CI] | r0 (0098): − own |
|---|---|---|---|---|
| own | 2.050 | 2.013 | — | — |
| swapped | 3.467 | 3.522 | +1.510 [+1.415, +1.602] | +1.542 |
| zeroed | 7.929 | 8.081 | +6.068 [+5.895, +6.239] | +5.479 |
| no image | 7.777 | 7.937 | +5.925 [+5.754, +6.092] | +5.129 |
| text-only | 7.715 | 7.858 | +5.845 [+5.675, +6.013] | +5.006 |
| untrained init | 7.445 | 7.516 | +5.503 [+5.334, +5.668] | +5.349 |

- **The 0100 rule holds:**
  - swapped lower bound +1.415 ≥ +0.5;
  - zeroed +5.895 ≥ +1.0;
  - no image +5.754 ≥ +1.0.
  **Rung 1 keeps vision.**
- **0096's gate 2 also holds,** though it was set for the 8B.
- **Demo captions:** they match the photos. One miss: "a helicopter" for the men on a tower.

## What it settles
- **The smaller reader is not the cause of M2a's failure.** The swap costs as much as with the 8B. Own CE is 0.12 higher, as a smaller reader would give [I].

## Next
- **Rung 2:** letterbox 448.
