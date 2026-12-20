# 0104: Ladder rung 4 (M2a's optimiser) keeps vision

- **Date:** 2026-12-20
- **Status:** accepted (result against the rule frozen in 0100)
- **Work package:** Phase 9, package 2
- **Branch:** `phase9-replicate`, commit `fc730d0`

## Runs [V, the box's output and `hf://buckets/keypa/sightline-runs/ladder/r4/`]
- **The change:** rung 3 plus M2a's optimiser (0083, 0084):
  - LR 1e-4, batch 32 (micro-batch 8 × 4), warmup 50, weight decay 0.1;
  - cosine to 0 over 1,500 steps, bf16 autocast; the loss stays in fp32 (0099).
- **Train:** 1,500 steps at 1.550 s per step, about 39 minutes.
  - Twice r3's time per step, because each step has twice the captions: 0.048 s per caption either way. 48,000 captions seen, against 24,000 before.
  - Final loss 1.879; mean over the last window 1.938 (r3: 1.984).
  - **Gradient norm mean 1.264, max 1.507** (r3: 1.957 and 6.871; r2: 0.685 and 0.878).
- **Eval:** the 79 fixed images at 256 tokens, in the template format.

## Result

| Condition | Gate-32 CE | 79 × 5: mean CE | − own [95 % CI] | r3 (0103): − own |
|---|---|---|---|---|
| own | 2.049 | 1.984 | — | — |
| swapped | 3.416 | 3.467 | +1.484 [+1.397, +1.570] | +1.537 |
| zeroed | 8.556 | 8.768 | +6.785 [+6.611, +6.959] | +6.758 |
| no image | 8.885 | 9.001 | +7.017 [+6.844, +7.189] | +6.991 |
| text-only | 8.885 | 9.001 | +7.017 [+6.844, +7.189] | +6.991 |
| untrained init | 8.357 | 8.484 | +6.501 [+6.304, +6.694] | +6.475 |

- **The 0100 rule holds:**
  - swapped lower bound +1.397 ≥ +0.5;
  - zeroed +6.611 ≥ +1.0;
  - no image +6.844 ≥ +1.0.
  **Rung 4 keeps vision.**
- **Zeroed, no image, text-only and init have the same CE as r3** [V]. None of them uses the trained projector, and r3 and r4 share the reader, prompt and init. Only own and swapped can move.
- **Demo captions:** right in outline, with some invented details:
  - "Two people standing in front of a gate with a camera."
  - "A man is climbing a ladder to get into a window."

## What it settles
- **M2a's optimiser is not M2a's cause.** The swap costs +1.48, inside r3's range. The LR, batch, weight decay, schedule and bf16 autocast each leave the image in use.
- **0103's [U] on gradient norms:** r4 runs the same template with a different LR and batch, and its norms sit between r2's and r3's, with no spikes. So the template alone does not set them [I]. This stays an observation; nothing fails because of it.

## Next
- **Rung 5:** random init (`kimi_mlp` without the token-alignment init).
- **Then rung 6:** M2a's `mlp2` projector.
