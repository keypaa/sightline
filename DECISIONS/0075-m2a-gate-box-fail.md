# 0075: The M2a data gate fails on contradiction, driven by count turns

- **Date:** 2026-12-16
- **Status:** accepted (owner, 2026-12-16)
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`

## Context
- **The run:** the 0049 gate sample (500 real + 500 planted claims, `--sample-seed 0`, 0052), judged on the RTX box by Gemma 4 and Inkling 2 Mini (0074).
  - Run record [V, `hf://buckets/keypa/sightline-runs/m2a_grounding/box/run.json`]: sightline 632d50b, vLLM 0.35.0, transformers 5.27.1.
  - Model revisions: `google/gemma-4-26B-A4B-it` 4d7ae498…, `thinkingmachines/Inkling-2-Mini` 5703cc20….
- **Completeness** [V, `box/verdicts.jsonl` 2,000 rows, `blind.jsonl` 500 rows]: `n_unjudged` 0 and 0 error rows for both models; 500 blind answers.
- **Time:** Gemma 19:41–19:44 UTC, Inkling 19:44–19:50 UTC.
- **Images:** 5 of the 19,962 failed to download on the box. None is in the sample, since every sampled claim was judged.

## Result
A claim counts as wrong if either verifier says "false" (`ClaimResult.contradicted`, `claims.py`).

| 0049 gate | Result | Threshold | |
|---|---|---|---|
| Real claims contradicted | 67/500 = 0.134; cluster-bootstrap upper 95 = **0.164** (Wilson 0.167) | ≤ 0.15 | **fail** |
| Planted claims rejected | 482/500 = 0.964 | ≥ 0.90 | pass |
| Human agreement | not measured | ≥ 0.85 | open |
| Blind reproduced | 51/500 = 0.102 | [U] | reported only |

The thresholds were frozen before the run (0049 item 9), so this is a fail. They are not moved.

**Real claims by type** [V]. Each type has n = 83 or 84; the sample is stratified by type.

| Type | Gemma false | Inkling false | Either |
|---|---|---|---|
| count | 20 | 17 | **28** |
| text | 12 | 4 | 13 |
| action | 9 | 3 | 11 |
| existence | 5 | 3 | 7 |
| spatial | 4 | 2 | 5 |
| colour | 2 | 2 | 3 |

**Planted claims by type** [V], n per type in brackets:

| Type | Gemma rejected | Inkling rejected | Either |
|---|---|---|---|
| colour (203) | 192 | 200 | 202 |
| count (214) | 170 | 172 | 197 |
| existence (50) | 48 | 50 | 50 |
| spatial (25) | 25 | 24 | 25 |
| text (8) | 8 | 8 | 8 |

- **Each verifier alone** on planted claims: Gemma 443/500 = 0.886, Inkling 454/500 = 0.908.
- **On real claims both verifiers said "false" for only 16** of the 67 flagged. Counts account for 19 of the 51 claims where only one said "false".

## Decision
- The corpus does not pass the 0049 gate. M2a training does not start on it.
- **The fix:** the count turns are replaced with counts from COCO's instance labels (owner, 2026-12-16; DECISIONS/0076). The gate is then re-run with the same sample rule, verifiers and thresholds.

## Evidence
- **[V] Counts are 44% of the corpus:** 19,989 of 45,699 turns, on 19,850 of 19,962 images, measured with `classify_claim` over `experiments/m2a_iter20k/conversations.jsonl`.
- **[V] Without counts,** the real-claim contradiction rate is 39/417 = 0.094.
- **[I] The count errors are mostly the annotator's.** The evidence lines name concrete miscounts of small numbers ("only one fire truck is visible", "only one paintbrush is visible on the newspaper"). No human check backs this.
- **[V] The verifiers count less well than they judge other attributes.** Count is each verifier's weakest planted type: 170/214 and 172/214.

## Consequences
- **The gated rate understates the corpus rate.** `sample_claims` draws about equal numbers per type, while counts are 44% of turns. With counts at about 34% contradicted, the share of wrong turns in the corpus is higher than 0.134 [I].
- **The gate on the fixed corpus** must therefore be read with the count share in mind; both numbers are reported.
- **COCO counts won't reach zero contradiction:** the verifiers' own count errors set a floor on what the re-run can show.

## Open items
- **[U] Human agreement (0049, ≥ 0.85).** The owner does not want to label by hand (0074 NOTES). Owner: project owner. Closing step: a record that keeps, shrinks or replaces the floor, before the next gate is read.

## NOTES
- **Cross-check with the 359 Kilo-judged claims** (`verdicts_kilo.jsonl`): not done yet. It is informational only.
