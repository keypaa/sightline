# 0081: The M2a human-agreement review: 50 real claims, judging the gate's verdict, weighted by stratum

- **Date:** 2026-12-16
- **Status:** accepted (owner, 2026-12-16: "Short review, ~50 items")
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`
- **Closes:** the human-agreement item left open by 0075, 0078 and 0080, under 0049's frozen floor (≥ 0.85). The floor is not changed.

## Context
- **The capped-count corpus passes** the contradiction and planted-error gates (0080). Human agreement is the third 0049 gate.
- **The review page** (`tools/m2a_review.py`) samples 0049 item 10's three strata:
  - verifiers disagree;
  - both say true;
  - both say false.
- **The page's buttons read "Verifiers right / wrong",** which has no single meaning when the two verifiers disagree.

## Decision
- **Items:** 50 real claims (no planted claims, whose truth is known), drawn from the 500 real claims of the 0080 gate sample (cap-3 corpus, `--sample-seed 1`).
  - They are drawn with `stratify(..., sample=50, seed=0)`: 25 disagree, 12 both-true, 12 both-false, and 1 left over to fill.
  - The 500 real rows are written to `experiments/m2a_grounding/box_cap3/review_input.jsonl`, and the page is built from that file.
- **What a click means:** the reviewer judges the gate's verdict, which the card shows.
  - The gate's verdict is **false** if either verifier said false, and **true** otherwise (`ClaimResult.contradicted`).
  - "Gate right" means the claim really is false when the gate says false, and really is true when it says true.
  - The buttons and the card say this in so many words.
- **All 50 items must be decided** before agreement is computed.
- **The estimator:** stratum-weighted agreement.
  - Each stratum's share of right calls is weighted by that stratum's share of the 500 real claims (a claim where both verifiers said can't-tell belongs to no stratum; a can't-tell beside a true or false counts as a disagreement, as in `_stratum`. Strata with no reviewed item are left out and the weights renormalised).
  - The gate passes if the weighted agreement is **≥ 0.85** (0049).
  - The raw share of the 50 and each stratum's own share are reported beside it.
- **The tool's changes:**
  - each card shows the gate's verdict;
  - the buttons read "Gate right" and "Gate wrong";
  - `gate.stratified_agreement` computes the estimator.
  - The decision vocabulary (`right` / `wrong`) and `decisions.jsonl` stay as they are.

## Consequences
- **One number answers 0049's question** for the corpus the gate measured, without the oversampled disagreements dragging it down.
- **Fifty items give a wide interval.** The estimate shows whether the verifier gate is roughly trustworthy; it is not a precise rate.
- **Disagreement items take the longest,** since the reviewer has to look closely. They are half of the review on purpose (0049 item 10).

## Open items
- **[U] The result.** Closing step: the owner's 50 decisions, merged with `--merge`, and the weighted agreement recorded in the gate-result record.
