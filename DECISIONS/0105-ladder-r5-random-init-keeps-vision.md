# 0105: Ladder rung 5 (random init) keeps vision

- **Date:** 2026-12-20
- **Status:** accepted (result against the rule frozen in 0100)
- **Work package:** Phase 9, package 2
- **Branch:** `phase9-replicate`, commit `fc730d0`

## Runs [V, the box's output and `hf://buckets/keypa/sightline-runs/ladder/r5/`]
- **The change:** rung 4 plus a random projector init: `kimi_mlp` with `projector.init_file=null`, so no token-alignment fold.
  - The override list sets `init_file` twice: rung 1's path, then `null`. The last one wins.
  - The untrained-projector row confirms it: gate CE 8.185, against 8.357 in r4, which started from the fitted init [V].
- **Train:** 1,500 steps at 1.550 s per step, about 39 minutes, batch 32.
  - Loss at step 10: 5.01 (r4: 5.95); final 1.864; mean over the last window 1.938 (r4: 1.938).
  - **Gradient norm mean 2.454, max 2.792** (r4: 1.264 and 1.507). Higher but steady, with no spikes.
- **Eval:** the 79 fixed images at 256 tokens, in the template format. The eval ran twice with identical output; the second console paste was cut off before the verdict line.

## Result

| Condition | Gate-32 CE | 79 × 5: mean CE | − own [95 % CI] | r4 (0104): − own |
|---|---|---|---|---|
| own | 2.046 | 1.983 | — | — |
| swapped | 3.519 | 3.541 | +1.558 [+1.466, +1.648] | +1.484 |
| zeroed | 8.556 | 8.768 | +6.785 [+6.614, +6.958] | +6.785 |
| no image | 8.885 | 9.001 | +7.018 [+6.847, +7.188] | +7.017 |
| text-only | 8.885 | 9.001 | +7.018 [+6.847, +7.188] | +7.017 |
| untrained init | 8.185 | 8.335 | +6.352 [+6.174, +6.532] | +6.501 |

- **The 0100 rule holds:**
  - swapped lower bound +1.466 ≥ +0.5;
  - zeroed +6.614 ≥ +1.0;
  - no image +6.847 ≥ +1.0.
  **Rung 5 keeps vision.**
- **Demo captions:** right in outline:
  - "Two men are standing in front of a gate."
  - "A man standing on a ladder outside of a building."
  - "Two men in a kitchen cooking together."

## What it settles
- **The token-alignment init is not M2a's cause.** From random weights, the same projector reaches the same own CE (1.983 vs 1.984) and a swap cost as large as any rung's. Under this recipe, the init changes where training starts, not where it ends [I].
- **Gradient norms:** the random init roughly doubles them against r4. This is an observation; nothing fails because of it.

## Next
- **Rung 6, the last:** M2a's `mlp2` projector (LayerNorm(4608), calibrated output scale), with everything above it kept.
  - If it keeps vision, the projector is cleared too. The only difference left from M2a is the data (captions vs our Q&A), which is package 3.
