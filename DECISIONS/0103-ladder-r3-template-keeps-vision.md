# 0103: Ladder rung 3 (the reader's chat template) keeps vision

- **Date:** 2026-12-20
- **Status:** accepted (result against the rule frozen in 0100)
- **Work package:** Phase 9, package 2
- **Branch:** `phase9-replicate`, commit `fc730d0`

## Runs [V, the box's output and `hf://buckets/keypa/sightline-runs/ladder/r3/`]
- **The change:** rung 2 plus Qwen3-4B's own chat template, with `enable_thinking=false`:
  - an empty think block before the caption;
  - placeholders with no `<|vision_start|>`/`<|vision_end|>` markers;
  - M2a's template hashes.
- **Train:** 1,500 steps at 0.762 s per step, about 19 minutes.
  - Final loss 2.156; mean over the last window 1.984 (r2: 1.945).
  - **Gradient norm mean 1.957, max 6.871; r2 had 0.685 and 0.878.** About 3× higher on average, with spikes 8× higher.
  - The loss curve does not show the spikes [V], and the run reaches the same loss. Clipping at 1.0 caps every step whose norm is above 1 [I].
- **Eval:** the 79 fixed images at 256 tokens, in the template format.

## Result

| Condition | Gate-32 CE | 79 × 5: mean CE | − own [95 % CI] | r2 (0102): − own |
|---|---|---|---|---|
| own | 2.077 | 2.010 | — | — |
| swapped | 3.533 | 3.547 | +1.537 [+1.448, +1.623] | +1.531 |
| zeroed | 8.556 | 8.768 | +6.758 [+6.586, +6.934] | +6.088 |
| no image | 8.885 | 9.001 | +6.991 [+6.818, +7.164] | +5.947 |
| text-only | 8.885 | 9.001 | +6.991 [+6.818, +7.164] | +5.868 |
| untrained init | 8.357 | 8.484 | +6.475 [+6.278, +6.666] | +5.497 |

- **The 0100 rule holds:**
  - swapped lower bound +1.448 ≥ +0.5;
  - zeroed +6.586 ≥ +1.0;
  - no image +6.818 ≥ +1.0.
  **Rung 3 keeps vision.**
- **No image and text-only are identical** under the template, as 0100 expects: the same prompt.
- **The image-free conditions cost about 1 nat more than in r2** [V]. Without the image, the template's prompt makes the reader expect a refusal [I]. Its text-only demo answer is "I'm unable to describe the image…", where r2's opened a think block.
- **Demo captions are longer and more specific:**
  - "A man is on a ladder working on an electrical tower."
  - "A young girl is looking at a small wooden house."
  - "A man is climbing a ladder to install something on the side of a building."

## What it settles
- **The template (think block, no vision markers) is not M2a's cause.** The swap costs the same as in r1 and r2.
- **[U] The higher gradient norm** may come from the template, or from this run alone.
  - **Owner:** the owner.
  - **Closing step:** compare with r4's gradient norms, since r4 changes the LR and the batch. Look further only if a later rung fails.

## Next
- **Rung 4:** M2a's optimiser.
  - LR 1e-4, batch 32 (8 × 4), warmup 50, weight decay 0.1;
  - cosine to 0 over 1,500 steps, bf16 autocast.
