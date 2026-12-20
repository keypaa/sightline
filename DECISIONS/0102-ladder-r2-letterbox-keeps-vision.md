# 0102: Ladder rung 2 (letterbox 448) keeps vision

- **Date:** 2026-12-20
- **Status:** accepted (result against the rule frozen in 0100)
- **Work package:** Phase 9, package 2
- **Branch:** `phase9-replicate`, commit `fc730d0`

## Runs [V, the box's output and `hf://buckets/keypa/sightline-runs/ladder/r2/`]
- **The change:** rung 1 plus M2a's letterbox: `tower.canvas=448`, Kimi's default patch limit. Every image now gives 256 tokens.
  - For a 3:2 photo, about 170 tokens show the photo and the rest show grey [I, the letterbox geometry].
  - Under Kimi's resize the same photo gave 280 tokens.
- **The box:** a new one (the earlier one was reclaimed). The data stage reran there with the same 40,504 rows at the same pins.
- **Train:** 1,500 steps at 0.759 s per step, about 19 minutes. Final loss 2.149; mean over the last window 1.945 (r1: 1.976); gradient norm mean 0.685, max 0.878.
- **Eval:** the 79 fixed images, 256 tokens each, so the swap stays exact.

## Result

| Condition | Gate-32 CE | 79 × 5: mean CE | − own [95 % CI] | r1 (0101): − own |
|---|---|---|---|---|
| own | 2.069 | 1.990 | — | — |
| swapped | 3.497 | 3.520 | +1.531 [+1.436, +1.623] | +1.510 |
| zeroed | 7.925 | 8.077 | +6.088 [+5.913, +6.257] | +6.068 |
| no image | 7.777 | 7.937 | +5.947 [+5.775, +6.117] | +5.925 |
| text-only | 7.715 | 7.858 | +5.868 [+5.696, +6.035] | +5.845 |
| untrained init | 7.331 | 7.487 | +5.497 [+5.335, +5.655] | +5.503 |

- **The 0100 rule holds:**
  - swapped lower bound +1.436 ≥ +0.5;
  - zeroed +5.913 ≥ +1.0;
  - no image +5.775 ≥ +1.0.
  **Rung 2 keeps vision.**
- **No image and text-only are the same as r1 to 4 decimals** [V]. Those conditions carry no image, so they don't depend on the resize.
- **Demo captions:** mostly right. The girl entering the cabin becomes "standing on a wooden ladder"; the men on a tower are now "on a ladder on top of a tower", closer than r1's "helicopter".

## What it settles
- **The letterbox is not M2a's cause.**
  - Every difference moves by less than 0.03 nats, inside the intervals.
  - Own CE is 0.02 lower than r1's, despite about 40 % fewer tokens on the photo for a 3:2 image.
  - The grey padding tokens don't stop the reader using the image.

## Next
- **Rung 3:** the reader's chat template (empty think block, no vision markers).
