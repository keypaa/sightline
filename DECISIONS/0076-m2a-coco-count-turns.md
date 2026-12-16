# 0076: M2a count turns come from COCO instance labels, not the annotator

- **Date:** 2026-12-16
- **Status:** accepted (owner, 2026-12-16). Amended the same day, before its first commit or use: the count turns are balanced across answers (owner's choice after the first build gave 74% "One.").
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`
- **Supersedes:** for count turns only, the annotator's answers under 0049 and 0063. Every other turn stays as annotated.

## Context
- **The 0049 gate failed on contradiction** (0075). The cause is the count turns: 28 of 83 are contradicted, and they are 44% of the corpus's turns.
- **The annotator (Qwen3.6-27B-FP8) miscounts small numbers too,** so a stricter prompt was not chosen.

## Options considered
1. **COCO counts:** take the answer from COCO's instance labels (chosen).
2. **A stricter annotator prompt,** with counts only for 1–4 clearly separate objects. Nothing would check the count except the gate itself.

## Decision
- **No re-annotation.** Each conversation's turns that `classify_claim` labels `count` are removed. One COCO-derived count turn takes the place of the first of them.
- **Source:** `instances_train2017.json` from `annotations_trainval2017.zip` (images.cocodataset.org).
  - zip SHA-256 113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268;
  - json SHA-256 610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d [V].
  - The file is kept in `artifacts/coco/`, which git ignores.
- **COCO image id:** read from `file_name` (`000000506045.jpg` → 506045).
- **A category is eligible when all of these hold:**
  - it has 1 to 5 instances in the image;
  - none of its instances is `iscrowd`;
  - none of its instances has `area` below 32 × 32 = 1,024 px², COCO's "small" class.
  - The cap of 5 also keeps clear of 0049 item 7, which sends counts of six or more to human review.
- **Balance:** every answer from One to Five gets the same number of count turns, so text alone scores at chance on the count question (AGENTS.md, proof of vision).
  - Only images that had a count turn and have an eligible category are candidates.
  - `assign_counts` fills each answer with the same number of images, starting with the rarest answer, in a seeded shuffle (seed 0). The number per answer is the largest one every answer can reach.
  - The assignment is made once over the whole corpus, so an image gets the same turn in `conversations` and in its split.
  - Candidates that get no assignment lose their count turns.
- **Choice of category:** when several eligible categories share the assigned count, one is picked with `random.Random(f"{seed}:{coco_id}")`, seed 0.
- **Question:** one of three fixed templates, chosen with the same generator:
  - "How many {plural} are there?"
  - "How many {plural} can you see?"
  - "How many {plural} are in the image?"
  - `{plural}` comes from a fixed table covering all 80 COCO categories (`sightline.m2a.coco_counts.PLURALS`).
- **Answer:** a capitalised number word, e.g. "Three.", as the annotator prompt requires.
- **Placement:**
  - the new turn takes the place of the first count turn;
  - any further count turns are dropped;
  - if the image has no assignment, all its count turns are dropped;
  - an image left with no turns leaves the corpus, and the split files are filtered to match.
- **Provenance on each changed row:**
  ```json
  "count_turn": {"source": "coco_instances_train2017", "category": "...", "n": 0, "template": 0, "decision": "0076"}
  ```
  - `prompt_sha256` and the model fields keep describing the turns the annotator wrote.
- **The gate is re-run unchanged:**
  - same rules: sample 500 + 500, seed 0 (0052);
  - same verifiers and blind model (0074);
  - same thresholds (0049).
  - Inputs are under `m2a_grounding/coco/`; output goes to `m2a_grounding/box_coco/`.

## Evidence
- **[V] The build** (`build_m2a.py coco-counts`, seed 0):

  | | Value |
  |---|---|
  | Candidate images (a count turn and an eligible category) | 17,165 of 19,962 |
  | Images with a count turn | 2,100 (420 per answer, One to Five) |
  | Images leaving the corpus (no turn left) | 28 |
  | Conversations kept | 19,934 |
  | Turns | 27,810 (was 45,699) |
  | Count turns | 2,100 (7.6% of turns; was 19,989, 44%) |

  - Splits: train 15,883 (1,664 count turns), val 1,986 (212), test 1,989 (220). Per answer, train is 314–344, val 33–60, test 36–54.
- **[V] All 2,100 count turns were rechecked** against `instances_train2017.json` by a separate script: category, count, crowd flag and area all match.
- **[V] Before balancing,** the first build gave a count turn to all 17,165 candidates, and 74% of the answers were "One.". Picking each image's largest count would still leave 59%. The annotator's own count answers were skewed too: "Two" 35%.
- **[V] Residual skew by category:** the best text-only guess from the category alone is right on 35.2% of count turns, against 20% chance. "person" (623 turns) leans to larger counts; "dining table" (42) is 48% "One".
- **[V] Removed turns:** 101 of the removed turns were not "how many" questions. `classify_claim` labels any turn containing a number word as a count, and the gate uses the same classifier.
- **Hashes** (SHA-256):
  - `experiments/m2a_iter20k/conversations_coco.jsonl` 2f32cad7…
  - `split_train_coco.jsonl` f0960f59…, `split_val_coco.jsonl` b00a861f…, `split_test_coco.jsonl` 64bcbd40…
  - `experiments/m2a_grounding/coco/claims.jsonl` 852412b6… (27,810 claims)
  - `experiments/m2a_grounding/coco/planted.jsonl` 6d740308… (21,630 planted)
- **[V]** The 0075 tables.
- **[S]** COCO's area threshold for "small" objects (32²) is the one its detection evaluation uses (cocodataset.org, detection eval).

## Consequences
- **Count answers become ground truth** for the labelled categories, independent of both verifiers.
- **The corpus shrinks a lot:** turns drop from 45,699 to 27,810, and count turns from 44% to 7.6%. Colour is now most of the corpus (19,448 of 27,810 claims).
- **Text-only answering is not fully at chance:** the category still predicts the count better than chance (35% against 20%). The blind run reports this, and it is not hidden.
- **Count questions are templated.** That is weaker than free wording: M1 showed count can depend on one template (`zenno/memory/findings.md`). The claim "M2a teaches counting in general" is not made from this corpus.
- **Not claimed:** "zero count errors". COCO can miss unlabelled instances, and the verifiers miscount too: count was their weakest planted type in 0075.

## Open items
- **[U] Human agreement (0049).** Carried over from 0075.
