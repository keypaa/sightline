# 0110: A format-free Q&A check of both projectors; the reading is frozen before the run

- **Date:** 2026-12-21
- **Status:** accepted (owner, 2026-12-21, plan approved). Frozen before the run.
- **Work package:** Phase 9, package 3 (continued)
- **Branch:** `phase9-replicate`
- **Supersedes:** 0108's record numbering only. Part B's design and result records now follow this check's result record (0111).

## Context
- **0109:**
  - M2a's `m2a_fmt` projector fails rung 7. Swapping its image costs +0.040 on captions and +0.043 on its own Q&A.
  - Rung 6's Q&A cell was confounded by answer format: its own CE is 4.1, because it never learned one-word answers.
- **The owner chose (2026-12-21)** a format-free check before Part B.
- **The question:** does a caption-trained projector carry the image content M2a's questions ask for, where the Q&A-trained one does not?
- **The instrument exists** [V, `tools/g2_blink.py --instrument coco_test`, `src/sightline/m2a/indist.py`]. It is 0088's in-distribution check:
  - the count and colour turns of the cap-3 **test** split, each scored as a single-turn prompt;
  - by mean log-probability over a fixed answer set: One./Two./Three., and 11 colours each with a full stop.
  
  Every choice has the same one-word form, so the answer format cancels in the ranking [I].
  - It ran on the pre-fix M2a projector: 0089 found counts +0.063 [+0.013, +0.112] and colours −0.005 [−0.019, +0.009].
  - It never ran on `m2a_fmt` (0095).
- **It runs under rung 6's config unchanged** [V, read]:
  - `Models.visual` casts features to fp32;
  - prompts go through `Reader.prompt_list`, so they use the template;
  - letterbox 448 gives 256 tokens per image, so `splice` is exact.

## Decision
- **Projectors:** r6 (`ladder/r6`) and `m2a_fmt` (`m2a_train/m2a_fmt`), both under rung 6's config, as in 0108.
- **Items, conditions and statistic:** 0088's, unchanged.
  - Items: 528 count items and 1,514 colour items.
  - Conditions: image, blank (white canvas), mismatched (another conversation's image with a different answer, seed 0), no tokens.
  - Statistic: accuracy per condition, and image minus the best control, by paired bootstrap resampling conversations (10,000, seed 0).
- **Route:** `STAGE=crossindist bash replicate.sh`, synced to `hf://buckets/keypa/sightline-runs/crosseval/`.

## Frozen criteria
- **A projector's image carries content on a set** when image − best control has a lower bound above 0 (0088's rule).
- **Reading, decided by colours:**

| r6 colours | `m2a_fmt` colours | Reading | Next |
|---|---|---|---|
| carries | does not | Caption training teaches image content that our Q&A training does not. The Q&A data, or its objective, is the cause. | The owner chooses between a data or recipe fix and Part B. |
| does not | does not | Neither projector's content reaches a one-word colour choice. This measure can't separate them. | Part B (`qa_r0`), as 0108 planned. |
| carries | carries | `m2a_fmt` carries colour content after all. This conflicts with its +0.043 swap gap; recorded as such. | Re-plan. |
| does not | carries | Unexpected; recorded as it is. | Re-plan. |

- **Counts** are reported for both projectors with the same rule, but don't decide the reading.
- **Reported, not gated:**
  - per item, the paired difference in image-condition accuracy, r6 minus `m2a_fmt`, bootstrapped by conversation;
  - accuracy against chance (1/3, 1/11).

## Also in this package
- **The untrained-init row of `tools/image_dependence.py` is seeded** (0109 NOTES). The random `KimiProjector` is built under a fixed seed (0), in a forked RNG so nothing else moves.
  - The row stays reported only.
  - Rung 7's caption numbers are unaffected: own, swapped, zeroed and no image don't use it.
