# 0082: Human agreement passes (0.959 weighted), so the capped-count M2a corpus passes the 0049 data gate

- **Date:** 2026-12-17
- **Status:** accepted (owner, 2026-12-17)
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`
- **Closes:** the human-agreement item of 0075, 0078 and 0080, under the review rules of 0081.

## Context
- **The other two gates already pass** (0080, cap-3 corpus, seed-1 sample):
  - contradiction upper 95 = 0.127 (≤ 0.15);
  - planted rejection = 0.966 (≥ 0.90).
- **The review:** the owner reviewed 50 real claims on the review page (0081) on 2026-12-17.
  - Drawn with `stratify(..., 50, seed 0)` from the 500 real claims of that sample: 25 disagree, 13 both-true, 12 both-false.

## Result
Inputs [V]:
- export: `experiments/m2a_grounding/box_cap3/m2a_review_decisions.json` ffb85092…;
- merged decisions: `decisions.jsonl` 470ed5a5… (50 rows, 0 rejected);
- the claims the page was built from: `review_input.jsonl` ea6707f9….

The 50 decided claims are exactly the 50 on the page.

| Stratum | Share of the 500 | Reviewed | Gate right |
|---|---|---|---|
| both verifiers say true | 0.890 | 13 | 13 |
| verifiers disagree | 0.078 | 25 | 12 |
| both verifiers say false | 0.030 | 12 | 12 |
| both can't-tell (no stratum) | 0.002 | 0 | — |

- **Weighted agreement (0081's estimator): 0.959** against a floor of ≥ 0.85, so the gate **passes**.
- **Raw share of the 50:** 37/50 = 0.74. Disagreements are half the review on purpose, so this is not the estimate.
- **The interval is wide.** Weighting each stratum's Wilson lower bound gives 0.735 (13/13 → 0.772, 12/25 → 0.300, 12/12 → 0.758). That's context only: 0049 and 0081 set the floor on the estimate, not on a bound.

## Evidence
- **[V] Every one of the 13 "wrong" calls is a disagreement** where the gate said false and the owner judged the claim true.
  - In 11 of the 13, Gemma 4 gave the false verdict; in 2, Inkling 2 Mini did.
  - By type: count 3, existence 4, action 2, spatial 2, text 1, colour 1.
- **[V] No missed errors were found:** the owner agreed with all 13 claims both verifiers called true, and with all 12 they both called false.
- **[I] The gate's contradiction rate overstates the corpus's real error rate.** The "either verifier says false" rule wrongly flags about half the disagreements (13 of 25).

## Decision
- **The capped-count M2a corpus passes the 0049 data gate:**
  - contradiction 0.127 (≤ 0.15);
  - planted rejection 0.966 (≥ 0.90);
  - human agreement 0.959 (≥ 0.85).
- **The corpus for M2a training** is `experiments/m2a_iter20k/conversations_cap3.jsonl` with `split_{train,val,test}_cap3.jsonl` (hashes in 0079), stored in `hf://buckets/keypa/sightline-runs/m2a_iter20k/`.
- **The local image cache `artifacts/m2a_images` is deleted** now that the gate is closed (owner instruction, "After the gate"). It can be rebuilt with `build_m2a.py stage-images`, which checks each SHA-256.

## Consequences
- **M2a training can start** on this corpus, under 0071's training path. It is a new work package, with its own plan and approval.
- **Gemma 4 is the stricter verifier,** and the false-positive source in this review. Any later filtering by the verifiers should take that into account.

## Open items
- **[U] Blind-answerability threshold (0049).** Measured at 0.102 overall, 0/83 on counts and 20/83 on text. It is still not a gate.

## NOTES
- **The Kilo cross-check** (`verdicts_kilo.jsonl`) is still not done. It is informational only.
- **`artifacts/coco/`** (the COCO annotations, 0076) is kept, since it is needed to rebuild the count turns.
