# 0078: The M2a gate fails again with COCO count turns; the verifiers disagree with COCO on counts of 4–5

- **Date:** 2026-12-16
- **Status:** accepted (owner, 2026-12-16)
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`

## Context
- **The run:** the 0049 gate re-run on the COCO-count corpus (0076).
  - Sample: 500 real + 500 planted, seed 0 (0052).
  - Verifiers: Gemma 4 + Inkling 2 Mini (0074), on the RTX box, 2026-12-16, 20:08–20:14 UTC, sightline 942cf30.
- **Where the output went:** it was meant for `m2a_grounding/box_coco/`, but it went to `box/`.
  - The box still had the previous `judge.sh`, which set `OUT=box` before updating itself, and the new copy kept that value.
  - The judge resumes by `claim_id` (a hash of the claim's content), so 178 of the 1,000 sampled claims reused their 0075 verdicts and 822 were asked anew. The verdicts are valid: same claim, same prompt hash, same models.
  - Afterwards [V]:
    - the bucket's `box/` was restored to its 0075 contents (its first 2,000 verdict and 500 blind rows were unchanged);
    - the whole run was copied to `box_coco/`;
    - `judge.sh` now reads its settings only after updating itself, and prints them.
- **Completeness** [V]: 1,000 claims × 2 models, 0 error rows, `n_unjudged` 0. The 5 images that failed on the earlier run were fetched this time.

## Result
Recomputed from `box_coco/verdicts.jsonl`, restricted to the seed-0 sample of `coco/claims.jsonl` and `coco/planted.jsonl` [V]:

| 0049 gate | Result | Threshold | |
|---|---|---|---|
| Real claims contradicted | 75/500 = 0.150; cluster-bootstrap upper 95 = **0.182** | ≤ 0.15 | **fail** |
| Planted claims rejected | 482/500 = 0.964 | ≥ 0.90 | pass |
| Human agreement | not measured | ≥ 0.85 | open |
| Blind reproduced | 38/500 = 0.076 (count: 0/84) | [U] | reported only |

**Real claims by type** (n, Gemma false, Inkling false, either, both):

| Type | n | Gemma | Inkling | Either | Both |
|---|---|---|---|---|---|
| count | 84 | 18 | 23 | **32** | 9 |
| existence | 83 | 8 | 8 | 13 | 3 |
| action | 83 | 7 | 5 | 11 | 1 |
| text | 83 | 8 | 3 | 9 | 2 |
| spatial | 83 | 4 | 3 | 7 | 0 |
| colour | 84 | 2 | 2 | 3 | 1 |

- **Count claims flagged by either verifier, by answer** (n in brackets): One 1 (16), Two 5 (17), Three 8 (18), Four 5 (13), Five 13 (20).
- **Without counts:** 43/416 contradicted, upper 95 = 0.134 [V].

## Evidence
- **[V] Every count answer matches COCO** (0076, all 2,100 rechecked). A flagged count claim means one of two things:
  - the verifier saw a different number;
  - COCO's labels miss or mislabel instances.
- **[V] The verifiers mostly see fewer objects.** Their evidence lines read "four bottles" for COCO's 5, "three zebras" for 5, and "only three people are clearly visible" for 5.
- **[V] Some cases are COCO's own fault:**
  - "dozens of books visible on the shelves" for COCO's 5 books: unlabelled instances;
  - "no hot dogs, … sandwiches" for COCO's 4 hot dogs: COCO's label differs from what the verifier sees.
- **[I]** Without a human check, the flagged count claims can't be split between verifier miscounts and COCO errors.

## Decision
- The COCO-count corpus does not pass the 0049 gate. M2a training does not start on it.
- The thresholds are not moved. The next step is the owner's choice and gets its own record.

## Open items
- **[U] Human agreement (0049).** Carried over from 0075.
