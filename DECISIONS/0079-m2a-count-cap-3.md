# 0079: M2a COCO count turns are capped at three, and the next gate draws a new sample

- **Date:** 2026-12-16
- **Status:** accepted (owner, 2026-12-16: "Cap counts at 3")
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`
- **Supersedes:**
  - 0076's cap of 5 instances (now 3) and its balance over One to Five (now One to Three). The rest of 0076 stands.
  - For the next gate run only, 0052's `--sample-seed 0` (now 1). The sample size and the thresholds (0049) stand.

## Context
- **The gate on 0076's corpus failed:** upper 95 = 0.182 (0078).
- **The flagged count claims grow with the count:** One 1/16, Two 5/17, Three 8/18, Four 5/13, Five 13/20.
- **The cause** is mostly verifiers seeing fewer objects than COCO labels, plus some COCO labelling errors (0078).

## Decision
- **A category is eligible** when it has **1 to 3 instances**, none `iscrowd`, none below 32 × 32 px. A category with 4 or more instances is not counted.
- **Balance:** every answer One, Two and Three gets the same number of count turns. The `assign_counts` rule from 0076 is unchanged otherwise.
- **The next gate uses `--sample-seed 1`.**
  - The cap was chosen after reading the seed-0 sample's results, so judging that same sample again would test the fix on the data that chose it.
  - The sample size (500 + 500), the verifiers and blind model (0074) and the thresholds (0049) are unchanged.
- **Output goes to `m2a_grounding/box_cap3/`,** with inputs from `m2a_grounding/cap3/`.

## Evidence
- **[V] The build** (`build_m2a.py coco-counts --suffix _cap3`, seed 0):
  - candidates: 16,760 images;
  - count turns: 5,193 (1,731 per answer);
  - 24 images leave the corpus;
  - 19,938 conversations and 30,903 turns remain.
- **[V] Splits:**
  - train 15,886 (One / Two / Three: 1,388 / 1,376 / 1,361);
  - val 1,986 (152 / 183 / 184);
  - test 1,990 (184 / 162 / 182).
- **[V] All 5,193 count turns were rechecked** against `instances_train2017.json`: category, count ≤ 3, crowd flag, area and answer word all match.
- **[V] Residual skew by category:** the best text-only guess from the category alone is right on 49.2% of count turns, against 33.3% chance. Under 0076 it was 35.2% against 20%.
- **Hashes** (SHA-256):
  - `conversations_cap3.jsonl` 19c279f7…
  - splits: train bafee89e…, val 6603eaf2…, test 90b11174…
  - `cap3/claims.jsonl` 952daa12… (30,903 claims; count 5,193)
  - `cap3/planted.jsonl` 27678eb7… (24,723)
- **Box run:** `IN=cap3 OUT=box_cap3 SAMPLE_SEED=1 bash judge.sh`.

## Consequences
- **No count turns of four or five:** the corpus does not teach counting past three. This is recorded as a limit, not a result.
- **The risk is a third fail:** Three was still flagged 8 times in 18. If the gate fails again, counts leave the verifier gate only through a new record (option 2 in 0078's follow-up), not by moving a threshold.

## Open items
- **[U] Human agreement (0049).** Carried over from 0075.
