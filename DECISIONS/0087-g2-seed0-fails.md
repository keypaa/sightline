# 0087: G2 fails on seed 0. On BLINK the image beats the best control by +0.008 (CI −0.047 to +0.062)

- **Date:** 2026-12-18
- **Status:** accepted. A negative result, read against 0086's frozen rule.
- **Work package:** Phase 8, package 2 (evaluation)
- **Branch:** `phase7-m2a`

## Context
- **What ran:** `STAGE=g2 bash train.sh` on the RTX box, 2026-12-18 21:21–21:26 UTC.
  - commit 5ac72e6; 0.0834 GPU-hours;
  - the projector from 0085 (seed 0, step 1,500, LR 1e-4).
- **Evidence:** [V] `hf://buckets/keypa/sightline-runs/m2a_train/experiments/g2/seed0/` (`run.json`, `summary.json`, `items.jsonl`). The frozen-module hash check passed.
- **The smoke run before it** (24 items, no verdict) checked the plumbing. All scores were finite.

## Result: pooled over 793 items
| Condition | Accuracy | Wilson 95 % |
|---|---|---|
| image | **0.410** | 0.376–0.444 |
| blank | 0.369 | 0.337–0.404 |
| mismatched | 0.396 | 0.363–0.430 |
| no-tokens (best control) | 0.402 | 0.369–0.437 |

- Chance, the mean of 1 / number of choices: 0.387.
- **Image minus best control (no-tokens): +0.0076, paired bootstrap 95 % CI −0.0467 to +0.0618.**
- McNemar against no-tokens: 237 against 243 discordant items, p = 0.82.
- **0086's rule (lower bound above 0) is not met. G2 fails on seed 0.** Per 0086, seeds 1 and 2 are not trained; the owner decides what comes next.

## Per task
| Task | n | Chance | Image | Blank | Mismatched | No-tokens |
|---|---|---|---|---|---|---|
| Counting | 120 | 0.25 | 0.342 | 0.125 | 0.250 | 0.308 |
| Relative_Depth | 124 | 0.50 | 0.516 | 0.516 | 0.516 | 0.516 |
| Spatial_Relation | 143 | 0.50 | 0.476 | 0.448 | 0.483 | 0.545 |
| Object_Localization | 122 | 0.50 | 0.574 | 0.566 | 0.574 | 0.434 |
| Relative_Reflectance | 134 | 0.333 | 0.269 | 0.269 | 0.269 | 0.425 |
| IQ_Test | 150 | 0.25 | 0.307 | 0.300 | 0.300 | 0.200 |

These are descriptive only; 0086 gates on the pooled number.

## Held-out loss (descriptive)
Over all 249 micro-batches of `split_val_cap3`:
- 0.729 with the image;
- 0.790 with the blank canvas;
- **so the blank costs +0.061.**

## Evidence and reading
- **[V] Answers collapse onto one option in several tasks,** whatever the image:
  - Relative_Depth: "A is closer." for all 124 items, in all four conditions;
  - Spatial_Relation: "No." for 127 of 143 with the image; "Yes." for 142 of 143 with no tokens.
  - Read from `items.jsonl`.
- **[V] Counting is the only task where the image condition beats every control:** 0.342 against at most 0.308. With 120 items, that is not significant on its own [I].
- **[I] On held-out COCO conversations the image lowers the loss** (0.061). So the projector carries some image information in distribution.
- **[I] Most BLINK single-image tasks ask about things the corpus never shows:**
  - marked points "A" and "B" (depth, reflectance);
  - drawn boxes (localization);
  - abstract puzzles (IQ test).

  The corpus is COCO photos with object, colour and count questions. An out-of-distribution instrument and weak image grounding both fit this result; it does not tell them apart.
- **[U] Which of the two it is.** An in-distribution check would tell them apart: the same likelihood scoring and controls on the cap-3 **test** split, whose answers are known. That is a diagnostic. It does not change this verdict.

## Open items
- **[U] The next step after a G2 failure.** Owner. Closing step: the owner's choice, recorded in 0088.
