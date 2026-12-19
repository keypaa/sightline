# 0093: The format fix passes its check: 32/32 greedy answers right, multi-turn included; the pooled-cosine flag is a shared component

- **Date:** 2026-12-19
- **Status:** accepted (result record for 0092's fix check)
- **Work package:** Phase 8, package 4
- **Branch:** `phase7-m2a`
- **Run:** `m2a_overfit32_fmt`, seed 0, at commit `e0952fa` (dirty: untracked data files, as noted in 0084). Trained 500 steps on 32 conversations at LR 3e-5, using 0.139 GPU-hours; diagnostics 0.022 GPU-hours.
- **Evidence:** `hf://buckets/keypa/sightline-runs/m2a_train/m2a_overfit32_fmt/experiments/` (`seed0/`, `diagnostics/summary.json`, `diagnostics/generations.jsonl`, logs).

## Result against 0092's frozen check
**Pass.** With the correct image, **32 of 32** greedy first answers match the expected answer [V, `generations.jsonl`]. Matching ignores case and a final full stop.

| Rows | 0091 (before the fix) | 0093 (after) |
|---|---|---|
| single-turn | 13/13 | 13/13 |
| multi-turn (two turns) | 5/19, two- and three-turn rows together | 18/18 |
| multi-turn (three turns) | | 1/1 |
| **all** | **18/32** | **32/32** |

How often each control still produces the expected answer:

| Condition | Right, of 32 |
|---|---|
| swapped (another training photo) | 9 |
| white | 3 |
| black | 1 |
| noise | 1 |
| zero | 0 |

[I] The 9 swapped hits are answers that the other photo shares or that the question's prior already gives: "Blue." for a sky, "Red." for a fire hydrant.

## The other measures (descriptive, as in 0090)
- **Answer loss after training:**

  | Condition | Loss |
  |---|---|
  | correct | 1.3e-6 |
  | swapped | 1.74 |
  | white | 2.62 |
  | black | 3.29 |
  | noise | 3.58 |
  | zero | 10.63 |

  At init, every condition scored 10.29 to 10.63. The image is used (0090's `image_used_by_overfit`: true).
- **Norm ratio** (visual over text): 1.27 at init, 1.91 after.
- **Gradients:** the reader and the tower received none (`gradient_bug`: false).
- **Feature similarity** [V, `summary.json`]:

  | Measure | Photos (32), mean / min | Colours (5), mean / min |
  |---|---|---|
  | raw pooled | 0.997 / 0.993 | 0.999 / 0.998 |
  | **centred pooled** | **−0.030 / −0.700** | **−0.213 / −0.842** |
  | per token | 0.842 / 0.819 | 0.976 / 0.968 |

## Reading
- **The format fix works.** The overfit now answers every multi-turn first question that it missed before. So the 0091 mismatch was the cause of the multi-turn failures.
- **The raw pooled-cosine flags (0090's `feature_bug` and `colour_lost_in_tower`) still trip,** because they were frozen on the raw cosine. They are not a feature bug [I, strong]:
  - Once the shared mean is removed, the images are no more alike than chance (mean −0.03).
  - The five colours point in clearly different directions (centred min −0.84).
  - The raw 0.997 is a large component that every image shares. A mean-pooled ViT output typically has one [S].
  - The other reproduction (0092 NOTES) takes the same layer, and its graft works.
- [I] The colours' per-token cosine (0.976) is high because a flat canvas gives near-identical tokens everywhere, except for the colour direction itself. This is a property of the probe, not of the tower.

## Next
Under 0092:
1. retrain seed 0 as `m2a_fmt` at LR 1e-4 (`STAGE=train LR=1e-4`);
2. run G2 (`STAGE=g2`), recorded in 0094;
3. run the in-distribution check (`STAGE=indist`), recorded in 0095.
