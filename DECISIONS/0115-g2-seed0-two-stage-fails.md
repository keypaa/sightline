# 0115: G2 seed 0 of the two-stage recipe fails: image − blank +0.014 [−0.016, +0.045]; three of six BLINK tasks get the same pick under every condition

- **Date:** 2026-12-22
- **Status:** accepted (result against 0114's frozen criteria)
- **Work package:** Phase 9, package 5
- **Run:** `STAGE=g2 PROJ=capqa` at commit `c8b4285`, 2026-12-22 10:05–10:12 UTC
  - Projector: `capqa` seed 0, step 1500.
  - Frozen hash OK.
- **Evidence:** `hf://buckets/keypa/sightline-runs/crosseval/crosseval_capqa/g2/seed0/` (`summary.json`, `items.jsonl`, `run.json`, `metrics.jsonl`) [V]

## Result against 0086 / 0114
**Fail.** BLINK val, six single-image tasks, 793 items, likelihood scoring.

| Condition | Accuracy | Wilson 95 % | `m2a_fmt` (0094) |
|---|---|---|---|
| **image** | **0.439** | 0.405–0.474 | 0.397 |
| blank (best control) | 0.425 | 0.391–0.460 | 0.392 |
| mismatched | 0.421 | 0.387–0.456 | 0.417 |
| no_tokens | 0.402 | 0.369–0.437 | 0.402 |
| chance | 0.387 | | |

- **Image − blank:** +0.014, 95 % CI [−0.016, +0.045]. The lower bound is not above 0.
- **McNemar:** b = 72, c = 83, p = 0.42.
- **Per 0114's table:** *the recipe grounds Q&A in distribution, not on BLINK. Stop and ask the owner.*

## Reported, not gated
- **Paired per-item image accuracy, `capqa` minus `m2a_fmt`:** +0.042 [+0.018, +0.066]. The two-stage projector scores higher on BLINK, but its controls rose by about as much.
- **Held-out `val_cap3` answer loss:**

  | | Image | Blank | Blank − image |
  |---|---|---|---|
  | `capqa` | 0.470 | 0.920 | **+0.450** |
  | `m2a_fmt` | 0.722 | 0.911 | +0.189 |

- **Per task** (image vs blank; paired bootstrap, descriptive):

  | Task | n | Chance | Image | Blank | Image − blank [95 % CI] | Image picks |
  |---|---|---|---|---|---|---|
  | Counting | 120 | 0.25 | 0.267 | 0.283 | −0.017 [−0.100, +0.067] | spread |
  | Relative_Depth | 124 | 0.50 | 0.516 | 0.516 | 0 | **choice 0 on all 124** |
  | Spatial_Relation | 143 | 0.50 | **0.601** | 0.483 | **+0.119 [+0.014, +0.224]** | spread |
  | Object_Localization | 122 | 0.50 | 0.574 | 0.566 | +0.008 | choice 1 on 121 |
  | Relative_Reflectance | 134 | 0.33 | 0.425 | 0.425 | 0 | **choice 2 on all 134** |
  | IQ_Test | 150 | 0.25 | 0.260 | 0.293 | −0.033 [−0.147, +0.073] | choice 1 on 146 |

- **[V] Four of six tasks are decided by the text of the choices, not the image.**
  - On Relative_Depth, Relative_Reflectance, Object_Localization and IQ_Test, the same choice wins on (nearly) every item and under every condition.
  - So the choice-text prior outweighs whatever the image adds.
  - The image changes the pick only on Counting and Spatial_Relation (41 % of items each).
- **[I] Spatial_Relation is the one task where the image helps** (+0.12, uncorrected for six tasks). It is the closest of the six to M2a's training questions, which ask about objects and colours in natural photos. Depth, reflectance, localisation boxes and IQ puzzles are far from them.

## Notes
- **One exploratory rescoring, done once, is uninformative.** I subtracted each choice's no-tokens score (a prior correction). Every condition then lands within 0.003 of the others, for both projectors. The no-tokens scores (about −10) dwarf the differences between conditions, so this correction mostly re-sorts by the no-tokens prior. Not used; not a gate.
- **Seeds 1–2 are not started.** 0114 stops the package here.

## Open items
- **[U] The owner's choice of the next step.** Closing step: a new plan record.
