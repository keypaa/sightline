# 0086: G2 is read on BLINK's six single-image val tasks, scored by likelihood, against the best of three image controls

- **Date:** 2026-12-18
- **Status:** accepted (owner, 2026-12-18, plan approved). Frozen before any G2 evaluation runs.
- **Work package:** Phase 8, package 2 (evaluation)
- **Branch:** `phase7-m2a`
- **Closes:** 0055's open item on control names. G2 uses G1's three controls (blank, mismatched, no-tokens), as AGENTS.md states.

## Context
- **G2** (roadmap §9.3, §9.4): vision-minus-blind is positive, with a paired CI that excludes zero, on a perception-style evaluation scored by likelihood (Baseten's Table 3 used BLINK). MMMU-Pro is secondary and descriptive.
- **Owner decision (2026-12-18): the loss criterion is descriptive.** Seed 0's training loss plateaued at 0.74 (0085). G2 is decided by vision-minus-blind alone, and a pass makes no claim that the loss matched Baseten's.
- **BLINK** (`BLINK-Benchmark/BLINK` @ `a3666eb249237ba3d5eca8db21176cc47967e040`, 0070) [V, datasets-server and hub API, 2026-12-18]:
  - 14 tasks; `val` carries answers, `test` does not;
  - each task has one parquet file per split, `<Task>/val-00000-of-00001.parquet`, with fields `idx`, `question`, `choices`, `answer` ("(D)" or "C"), `image_1`–`image_4`;
  - **six val tasks use one image:**

    | Task | Items |
    |---|---|
    | Counting | 120 |
    | Relative_Depth | 124 |
    | Spatial_Relation | 143 |
    | Object_Localization | 122 |
    | Relative_Reflectance | 134 |
    | IQ_Test | 150 |
    | **Total** | **793** |

  - The corpus was decontaminated against every BLINK image (0070, 0072).
- **The model saw exactly one image per conversation,** at the start of the first user turn (0071).

## Decision

### Instrument
- **Items:** all 793 val items of the six single-image tasks. A row with more than one image is refused, not dropped.
- **Limit of the claim:** the eight multi-image tasks are not evaluated, because the model was never trained on more than one image. A G2 pass says nothing about them.

### Prompt
- The user turn is the image placeholders followed by BLINK's `question` field. The options are not listed. It goes through the reader's own template with thinking off, as in training (`reader.prompt_ids`, `answer_instruction` "").

### Choices
Each choice is rendered in the corpus's answer style by one rule, the same for every task:
1. a whole number from 0 to 10 becomes its English word;
2. the first letter is upper-cased;
3. a "." is appended unless the text already ends in ".", "!" or "?".

For example: "3" → "Three.", "yes" → "Yes.", "Box A" → "Box A.", "A is closer" → "A is closer.".

### Score
- A choice's score is the **mean log-probability of its tokens plus the end token** (`reader.answer_ids`, the span training supervises), given the prompt.
- The prediction is the highest-scoring choice; a tie goes to the lowest index.
- The gold index comes from `answer`, with or without parentheses.

### Conditions
The trained projector is used in every condition; it runs in fp32, as in G1.
- **image:** the item's own image, letterboxed to 448 as in training.
- **blank:** G1's white canvas.
- **mismatched:** another image from the same task, whose gold index differs (`g1.mismatched_partners`, seed 0).
- **no-tokens:** the prompt without placeholders.

### G2 criterion (per seed)
- Pool the 793 items. Take the best of the three controls by accuracy. Compute the paired per-item difference: image correct minus that control correct.
- Paired bootstrap of the mean difference (`evaluate.paired_bootstrap`, 10,000 resamples, seed 0, 95 % percentile interval).
- **Pass if the lower bound is above 0.**
- Reported but not gated:
  - accuracy per task and condition;
  - chance per task (the mean of 1 / number of choices);
  - Wilson intervals;
  - McNemar between the image condition and the best control.

### Seeds
- Seed 0 is read first. If it passes, seeds 1 and 2 train under 0083 at LR 1e-4 and are evaluated the same way.
- **G2 passes when all three seeds pass.** If seed 0 fails, stop and ask the owner.

### Loss (descriptive)
- **Training:** the last-25 mean from the run record (0.743 for seed 0).
- **Held-out:** the teacher-forced answer loss over `split_val_cap3`, with the image and with the blank canvas.
  - The blank stands in for no-tokens here because it keeps every row's length and labels the same.
  - The difference between the two is reported as a second view of image use. It is not gated.

### Not in this package
- **MMMU-Pro:** generative, official parser, multi-image. A later package, descriptive only; it does not change the G2 verdict.

## Implementation
- `src/sightline/m2a/blink.py`: tasks, answer parsing, choice rendering, the item loader.
- `src/sightline/likelihood.py`: choice scoring, prediction, and the G2 report.
- `tools/g2_blink.py`: downloads the six val parquet files at the pinned revision, scores the four conditions, computes the held-out loss, and writes `experiments/m2a/g2/seed<N>/` (a RunRecord, `items.jsonl`, `summary.json`). It exits 0 only on a pass.
- `scripts/rtx/train.sh`: a `STAGE=g2` that fetches the checkpoint from the bucket.
- **Parity check, run as a unit test with a toy model:** the choice score equals minus the training objective (`objective.answer_only_loss`) on the same prompt and answer. Scoring and training therefore use the same objective.

## Open items
- **[U] The seed-0 G2 result.** Closing step: `STAGE=g2` on the box, recorded in 0087.
- **[U] Baseten's exact BLINK scoring** (prompt, normalisation). Not read [U]. The rule above is ours and is frozen here. Absolute BLINK numbers are therefore not comparable to theirs; the vision-minus-control difference is the claim.
