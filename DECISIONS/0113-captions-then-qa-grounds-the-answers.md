# 0113: Captions first, then Q&A, grounds the answers: colours +0.54 over the best control (M2a: +0.05); two-stage becomes the baseline

- **Date:** 2026-12-21
- **Status:** accepted (result against the criteria frozen in 0112)
- **Work package:** Phase 9, package 4
- **Branch:** `phase9-replicate`, commit `e8d5b8b`
- **Evidence:** [V]
  - training: `hf://buckets/keypa/sightline-runs/capqa/` (run record, metrics, `artifacts/seed0/projector.pt`);
  - evals: `crosseval/crosseval_capqa/{g2_indist,qa_dependence,image_dependence}/seed0/` (`summary.json`, items or rows, `run.json`).
  
  The frozen-hash check passed in every run.

## Training (`STAGE=capqa`, seed 0)
- **The run:** 1,500 steps at a median 0.997 s per step. It is `m2a_fmt`'s run in every field but the start: rung 6's weights and output scale (0112, configs diffed).
- **Loss:**

  | | Final | Last-window mean | Mean grad norm |
  |---|---|---|---|
  | **`capqa`** | **0.403** | **0.440** | 2.25 (max 3.51) |
  | `m2a_fmt` (0094) | 0.711 | 0.733 | 0.76 |

## Primary: 0088's format-free check (test split)

| Projector | Set | Image | Blank | Mismatched | No tokens | Image − best [95 % CI] |
|---|---|---|---|---|---|---|
| **`capqa`** | colours (1,514) | **0.842** | 0.299 | 0.162 | 0.046 | **+0.543 [+0.516, +0.570]** vs blank |
| `m2a_fmt` (0111) | colours | 0.371 | 0.287 | 0.325 | 0.046 | +0.046 [+0.026, +0.067] |
| **`capqa`** | counts (528) | **0.532** | 0.398 | 0.326 | 0.371 | **+0.134 [+0.076, +0.193]** vs blank |
| `m2a_fmt` (0111) | counts | 0.390 | 0.333 | 0.345 | 0.371 | +0.019 [−0.025, +0.063] |

- **Criterion (a)** (`capqa` colours, lower bound > 0): **+0.516. Holds.**
- **Criterion (b)** (per item, paired image-condition accuracy, `capqa` minus `m2a_fmt`, bootstrapped by conversation):
  - colours **+0.471 [+0.443, +0.499]. Holds.**
  - counts: +0.142 [+0.095, +0.188].
- **By 0112's table:** *caption alignment first gives more grounded answers than Q&A alone. Two-stage becomes the baseline; plan seeds 1–2 and G2.*
- **[V] The picks follow the image:**
  - `capqa`'s colour picks with the image (Red 311, Blue 269, White 228, Black 159, Green 150, Yellow 139) track the gold answers (Red 297, Blue 267, White 233, Black 152, Green 143, Yellow 135, 0088);
  - a mismatched image changes the pick on 82 % of items (`m2a_fmt`: 34 %);
  - mismatched accuracy falls to 0.162, below the question prior, as a projector that follows the image should.

## Reported: the Q&A set (`val_cap3`, 1,986 conversations)

| Condition | `capqa`: CE | − own [95 % CI] | `m2a_fmt` (0109): − own |
|---|---|---|---|
| own | **0.483** | — | (CE 0.728) |
| swapped | 1.093 | **+0.751 [+0.716, +0.787]** | +0.043 [+0.037, +0.049] |
| zeroed | 8.522 | +8.917 [+8.812, +9.022] | +8.621 |
| no image | 8.457 | +9.094 [+8.977, +9.210] | +8.799 |

- **Swapped − own by kind:**
  - colour (1,793 turns): +0.992 [+0.946, +1.036];
  - count (519): +0.137 [+0.113, +0.162];
  - other (754): +0.315 [+0.274, +0.358].
- **Paired per conversation, `capqa`'s swap gap minus `m2a_fmt`'s:** +0.708 [+0.674, +0.743].
- **[I] The held-out own CE fell by a third** (0.728 → 0.483), close to the training-loss drop. The lower training loss is image use, not memorising: swapping the image gives back most of the gain.

## Reported: the caption set (0100's rule, 79 images × 5)

| Condition | Mean CE | − own [95 % CI] | r6 (0107) |
|---|---|---|---|
| own | 3.606 | — | 2.221 |
| swapped | 4.529 | **+0.923 [+0.826, +1.021]** | +1.251 |
| zeroed | 8.768 | +5.162 [+5.013, +5.316] | +6.547 |
| no image | 9.001 | +5.395 [+5.238, +5.554] | +6.779 |

- **0100's rule passes:** swapped lower bound +0.826 ≥ +0.5. Q&A training keeps most of rung 6's caption vision; the swap cost goes from +1.25 to +0.92.
- **Own caption CE rose** (2.22 → 3.61): the captions now read like the Q&A style, listing colours and objects. The demo captions are long and colour-laden, image-specific, with some invented details. For example:
  - flickr_4: "A group of people cooking in a kitchen with various cooking tools and ingredients."
  - flickr_1: "A man in a white shirt and black pants is standing on a ladder with a camera, while a woman in a red dress is holding a mirror."
- **The untrained-init row** is now seeded (0110): gate 8.578.

## What it settles
- **[V] The recipe M2a lacked is a caption alignment stage before Q&A.** With the reader, tower, projector, optimiser and data all held fixed, starting stage 2 from rung 6:
  - raises grounded colour accuracy from 0.371 to 0.842;
  - raises the swap cost on the Q&A set from +0.04 to +0.75 nats.
- **[I] 0111's puzzle resolves.** Captions teach the projector to carry image content; Q&A then teaches the reader's answer frame to read it. Neither alone suffices: rung 6 can't answer, and `m2a_fmt` can't see.
- **[U] Seeds:** this is seed 0 of both stages. Rung 6 was seed 0, and `capqa` reused its order.

## Next (per 0112's table)
- **Plan seeds 1 and 2 of the two-stage recipe**, both stages, and **G2 (BLINK, 0086's frozen rule)** on the two-stage projector. This is a new package, in plan mode.
