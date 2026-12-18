# 0088: After G2's failure, an in-distribution check on the cap-3 test split's count and colour turns

- **Date:** 2026-12-18
- **Status:** accepted (owner, 2026-12-18, plan approved). Frozen before the run.
- **Work package:** Phase 8, package 2b (a diagnostic)
- **Branch:** `phase7-m2a`
- **Scope:** this check does not change G2's verdict. G2 stays the seed-0 failure of 0087.

## Context
- **G2 failed on seed 0** (0087): on BLINK, the image beats the best control by +0.008 (CI −0.047 to +0.062).
- **Held-out COCO answer loss falls by 0.061 with the image.** Most BLINK single-image tasks ask about marks and puzzles the corpus never shows.
- **The owner chose this check** before any recipe change (2026-12-18).
- **The owner also asked whether the projector can overfit:**
  - the 32-conversation overfit reached a last-50 loss of 1.16e-5 (0071 §7, 909d2b4) [V];
  - it was never scored with the image removed;
  - the owner chose not to add that ablation. This check tests image use on real photos instead.
- **The cap-3 test split** [V, `experiments/m2a_iter20k/split_test_cap3.jsonl`]: 1,990 conversations, 3,113 assistant turns.
  - It was never trained on, and was not used for the LR choice.
  - **"How many" turns:** 528, answered One. 184, Two. 162, Three. 182. They are balanced by construction (0076, 0079).
  - **"What colo(u)r" turns:** about 1,800, mostly one-word colours.

## Decision

### Items
Each qualifying assistant turn is one item. It is scored as a single-turn prompt: placeholders followed by that turn's question, as in 0086. Earlier turns are not included.

| Set | A turn qualifies if… | Choices | Chance |
|---|---|---|---|
| **counts** | the question starts with "how many", and the answer is One., Two. or Three. | those three | 1/3 |
| **colours** | the question starts with "what color" or "what colour", and the answer is one of 11 basic colours | the 11: Red, Blue, White, Black, Green, Yellow, Brown, Orange, Pink, Gray, Purple, each with a full stop | 1/11 |

- **Item counts** [V, a dry count with no model, before the run]:
  - counts: 528 items from 528 conversations (One. 184, Two. 162, Three. 182);
  - colours: 1,514 items from 1,499 conversations (Red. 297, Blue. 267, White. 233, Black. 152, Green. 143, Yellow. 135, Brown. 91, Orange. 61, Pink. 59, Gray. 45, Purple. 31).
- The question prefix is matched case-insensitively.
- Any other answer is left out, including two-colour answers such as "Black and white.".

### Scoring and conditions
These are 0086's:
- the mean log-probability of the answer tokens plus the end token, with the lowest index winning a tie;
- **image**, **blank**, and **no-tokens**;
- **mismatched:** the image of another conversation in the same set whose answer differs, chosen in a seeded order (seed 0). A turn from the same conversation never serves, because it shares the image.

### Statistics
- **Per set:** image minus the best control.
- **Paired bootstrap, resampling conversations:** turns of one conversation share an image, so they are kept together. 10,000 resamples, seed 0, 95 % percentile interval.
- **The image helps on a set** if the lower bound is above 0.

### Reading, frozen
| Outcome | What it favours | Next step |
|---|---|---|
| Both sets help | BLINK is out of distribution for this corpus | the data: BLINK-like tasks, or the 131k scale-up |
| Neither set helps | weak grounding | the recipe |
| Mixed | — | reported as it is; the owner decides |

## Implementation
- `src/sightline/m2a/indist.py`: the two item builders and the mismatched partners.
- `evaluate.paired_bootstrap(..., groups=)`: resamples whole groups. Without groups it behaves as before.
- `likelihood.g2_report` passes each row's `group` through to the bootstrap.
- `tools/g2_blink.py --instrument coco_test`: writes `experiments/m2a/g2_indist/seed<N>/`.
- `scripts/rtx/train.sh STAGE=indist`.

## Open items
- **[U] The result.** Closing step: the box run, recorded in 0089.
