# 0111: Format-free check: M2a's projector carries a little colour content and rung 6's carries none, the "unexpected" row of 0110, so we re-plan

- **Date:** 2026-12-21
- **Status:** accepted (result against the reading frozen in 0110)
- **Work package:** Phase 9, package 3 (continued)
- **Branch:** `phase9-replicate`, commit `28252ec`
- **Evidence:** [V] `hf://buckets/keypa/sightline-runs/crosseval/{crosseval_m2a_fmt,crosseval_r6}/g2_indist/seed0/` (`summary.json`, `items.jsonl`, `run.json`); the box's output. 0088's items on the cap-3 test split; 2,042 images encoded in 63 s per run.

## Result (0088's statistic: image minus the best control, bootstrap by conversation)

| Projector | Set | n | Image | Blank | Mismatched | No tokens | Image − best [95 % CI] | Carries? |
|---|---|---|---|---|---|---|---|---|
| `m2a_fmt` | colours | 1,514 | **0.371** | 0.287 | 0.325 | 0.046 | **+0.046 [+0.026, +0.067]** vs mismatched | **yes** |
| `m2a_fmt` | counts | 528 | 0.390 | 0.333 | 0.345 | 0.371 | +0.019 [−0.025, +0.063] vs no tokens | no |
| r6 | colours | 1,514 | **0.190** | 0.136 | 0.181 | 0.046 | **+0.009 [−0.013, +0.030]** vs mismatched | **no** |
| r6 | counts | 528 | 0.381 | 0.303 | 0.337 | 0.371 | +0.009 [−0.047, +0.066] vs no tokens | no |

Chance is 0.091 for colours and 0.333 for counts.

**Paired per item, image-condition accuracy, r6 minus `m2a_fmt`** (bootstrap by conversation):
- colours: **−0.182 [−0.212, −0.152]**;
- counts: −0.009 [−0.059, +0.040].

## Reading, by 0110's frozen table
- **r6 colours: does not carry. `m2a_fmt` colours: carries.** This is 0110's fourth row: *unexpected; recorded as it is; re-plan.*
- Neither Part B nor a fix starts on this record.

## What the picks show (descriptive, from `items.jsonl`; the tie rule picks the lowest index, as `likelihood.predict` does)

| Projector | Colour picks with the image (top 5) | Same pick for image and mismatched |
|---|---|---|
| `m2a_fmt` | Red 502, Blue 327, White 301, Black 122, Brown 94 | **66.1 %** |
| r6 | Blue 691, Green 313, Brown 173, White 141, Pink 103 | **36.3 %** |

- **[V] r6's image moves the answer a lot, but not towards the right colour.**
  - Swap the image and r6 changes its colour pick on 64 % of items; `m2a_fmt` changes on 34 %.
  - Yet r6 is right on only 0.190 with the true image, against 0.181 with a mismatched one.
  - Its picks lean to Blue (691 of 1,514).
- **[V] `m2a_fmt` mostly answers from the question.** Its picks track the question's usual colour (Red, Blue, White), as 0089 found pre-fix. It gains a small, real +0.046 from the true image. The format fix moved colours from −0.005 (0089) to +0.046.
- **[I] What each projector learned is shaped by its objective, and neither gives grounded attribute answers.**
  - **r6 (captions):** a large swap effect on captions (+1.25, 0107). Its embeddings strongly sway the frozen reader, but the reader doesn't turn them into the asked object's colour in a one-question frame.
  - **`m2a_fmt` (Q&A):** learns to lean on the question prior, and uses the image only a little.
- **[I] This revises 0109's reading.**
  - The caption measure (rung 7's +0.040) shows `m2a_fmt` carries little caption-relevant content.
  - It does not show that our Q&A data destroys image content that captions would provide: on M2a's own questions, the caption-trained projector does worse, not better.
  - "The data is the cause" holds only in the narrow sense that each objective teaches only itself.
- **[U] Whether a frozen 4B reader can read object attributes from any projector trained only on captions or only on our short answers.**
  - The owner's replication shows rich captions (0098).
  - Nothing yet shows grounded short answers from either recipe.

## Next
The owner chooses the next package (plan mode). The options are set out in the session.
