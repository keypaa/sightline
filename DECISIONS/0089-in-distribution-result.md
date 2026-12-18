# 0089: In distribution, the image helps on counts (+0.063) but not on colours (−0.005). Mixed, so the owner decides

- **Date:** 2026-12-18
- **Status:** accepted. A diagnostic read against 0088's frozen rule; G2 stays the 0087 failure.
- **Work package:** Phase 8, package 2b
- **Branch:** `phase7-m2a`

## Context
- **What ran:** `STAGE=indist bash train.sh` on the RTX box, 2026-12-18 from 21:34 UTC.
  - commit 9da8d3a; seed-0 projector at step 1,500;
  - 0.4322 GPU-hours, as the run record states.
- **Evidence:** [V] `hf://buckets/keypa/sightline-runs/m2a_train/experiments/g2_indist/seed0/` (`run.json`, `summary.json`, `items.jsonl`).
- **Items:** 2,042 in total, as 0088 counted them; the images encoded in 65 s.

## Result
| Set | n | Image | Blank | Mismatched | No-tokens | Best control | Image − best | 95 % CI (by conversation) | Helps? |
|---|---|---|---|---|---|---|---|---|---|
| counts | 528 | **0.434** | 0.343 | 0.354 | 0.371 | no-tokens | **+0.063** | +0.013 to +0.112 | **yes** |
| colours | 1,514 | 0.337 | 0.319 | **0.342** | 0.046 | mismatched | **−0.005** | −0.019 to +0.009 | **no** |

Chance is 0.333 for counts and 0.091 for colours.

**By 0088's frozen reading this is mixed:** counts help, colours don't. The owner decides the next step.

## Evidence and reading
- **[V] The colour answers barely depend on which photo is shown.**
  - The image and mismatched conditions pick the same colour for **83.2 %** of items.
  - The image and blank conditions agree on 68.8 %.
  - With an image (own or another), the picks follow the question's usual colour: Red 479, Blue 365, White 293, Black 153.
  - With no tokens, they collapse onto Orange (1,095) and Purple (266).
- **[I] So the photo's presence moves the reader into its answer mode,** and the question text decides which colour. The photo's own colour hardly reaches the answer.
  - Colour is the attribute a vision tower carries most plainly.
  - Training pushed the held-out loss only 0.061 below the blank-image loss (0087).
  - Together these point to a weak or broken path from pixels to the reader's input, not only to BLINK being out of distribution.
- **[V] Counts: accuracy by gold answer with the image** is One 0.402, Two 0.198, Three 0.676, against a "Three" prior in every condition. The gain over the controls is real but small.
- **[U] Where the colour information is lost.** It could be tower preprocessing (colour channels, normalisation), the features taken from the tower, the projector's output scale, or the training signal. Closing step: the owner's diagnostics package (2026-12-18), recorded in 0090:
  - the 32-conversation overfit retrained on the box, then evaluated with the correct, blank and swapped image (loss and greedy outputs);
  - the norm of the text embeddings against the projector's output, at init and after training;
  - gradient norms per module;
  - the pairwise cosine of pooled tower features across images;
  - the visual token count, the tower layer used, and any special or padding tokens.

## Open items
- **[U] The next step after this mixed result.** The owner has asked for the diagnostics above, before any recipe change.
