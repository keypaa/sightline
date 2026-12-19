# 0094: G2 seed 0 after the format fix fails again; the image's held-out loss benefit triples (0.061 → 0.189)

- **Date:** 2026-12-19
- **Status:** accepted (result record for 0092's retrain and G2 rerun)
- **Work package:** Phase 8, package 4
- **Branch:** `phase7-m2a`
- **Runs:** `m2a_fmt` seed 0, at commit `e0952fa`
  - **Training:** 1,500 steps at LR 1e-4 under 0083. Final loss 0.711, last-25 mean 0.733 (0085: 0.722 and 0.743). Frozen hash OK over 398 tensors.
  - **G2:** the frozen rule of 0086, unchanged.
- **Evidence:** `hf://buckets/keypa/sightline-runs/m2a_train/m2a_fmt/` (`artifacts/seed0/projector.pt`, `experiments/seed0/`, `experiments/g2/seed0/{summary.json, items.jsonl, metrics.jsonl, run.json}`).

## Result against 0086
**Fail.** BLINK val, six single-image tasks, 793 items, likelihood scoring [V, `g2/seed0/metrics.jsonl`]:

| Condition | Accuracy | Wilson 95 % |
|---|---|---|
| image | 0.397 | 0.364–0.432 |
| blank | 0.392 | 0.359–0.427 |
| **mismatched (best control)** | **0.417** | 0.384–0.452 |
| no_tokens | 0.402 | 0.369–0.437 |
| chance | 0.387 | |

- **Image minus best control:** −0.020, paired bootstrap 95 % CI from −0.040 to 0.000. The lower bound is not above 0.
- **McNemar, image against mismatched:** b = 41, c = 25, p = 0.064.
- **Per task, image against chance:**

  | Task | Image | Chance | Note |
  |---|---|---|---|
  | Counting | 0.175 | 0.25 | no_tokens scores 0.308 |
  | IQ_Test | 0.253 | 0.25 | |
  | Object_Localization | 0.566 | 0.5 | |
  | Relative_Depth | 0.516 | 0.5 | |
  | Relative_Reflectance | 0.425 | 0.333 | |
  | Spatial_Relation | 0.462 | 0.5 | |

  On every task, image equals mismatched or trails it.

## Descriptive (0086: the loss is not gated)
| Held-out `val_cap3` answer loss | 0087 (before the fix) | 0094 (after) |
|---|---|---|
| image | 0.729 | 0.722 |
| blank | 0.790 | 0.911 |
| **blank − image** | **0.061** | **0.189** |

## Reading
- **G2 fails for seed 0 again.** Under 0086, seeds 1 and 2 are not trained.
- **The fix tripled the image's benefit in distribution [V], but none of it transfers to BLINK [V].** The projector now carries more image information for the questions it was trained on.
- [I] Two causes remain, and the in-distribution rerun (0095) separates them:
  - the training signal is too weak, since short answers are often guessable from the question;
  - the projector learns only what our narrow corpus asks for (counts and colours).
- The owner's other reproduction (0092 NOTES) gets a held-out gap of +1.37 nats per token against a swapped image, on captions where the text alone is useless (language prior ≈ 6.97, against 2.03 with the image). The next package compares the training side with it.
