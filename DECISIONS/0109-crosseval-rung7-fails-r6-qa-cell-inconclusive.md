# 0109: Rung 7 (M2a's projector) fails; on the Q&A set rung 6 shows no larger swap gap, so per 0108 we plan again before Part B

- **Date:** 2026-12-21
- **Status:** accepted (Part A's result, against the criteria frozen in 0108)
- **Work package:** Phase 9, package 3
- **Branch:** `phase9-replicate`, commit `67fe76a` (the first attempt at `94b941b` ran only the caption cell; the Q&A tool failed to import, fixed in `67fe76a`)
- **Evidence:** [V] `hf://buckets/keypa/sightline-runs/crosseval/{crosseval_m2a_fmt,crosseval_r6}/` (`qa_dependence/seed0/` and `image_dependence/seed0/`, each with `summary.json`, `rows.jsonl`, `run.json`). The frozen-hash check passed in every run.

## 1. Cache and eval check: passes
- `m2a_fmt`'s own-image token-mean CE on `val_cap3`, scored live: **0.7275**, against 0094's 0.722 ± 0.03.
- **The live tower reproduces what M2a trained and was measured on.** The offline feature cache is ruled out as a cause.
- The tool also prints this check for r6 (`pass: false`, own 4.114). The check applies only to `m2a_fmt`; r6's value means nothing here.

## 2. Rung 7 verdict: fails
`m2a_fmt` on the caption set (0100's rule, unchanged):

| 79 × 5 captions | Mean CE | − own [95 % CI] | r6 (0107) |
|---|---|---|---|
| own | 3.564 | — | 2.221 |
| swapped | 3.604 | **+0.040 [+0.019, +0.062]** | +1.251 [+1.155, +1.345] |
| zeroed | 8.768 | +5.204 [+5.071, +5.340] | +6.547 |
| no image | 9.001 | +5.437 [+5.293, +5.581] | +6.779 |

- **Swapped lower bound +0.019 < +0.5.** Rung 7 does not keep vision; zeroed and no image pass.
- **Gate-32:** own 3.547, swapped 3.596. Both runs repeat this to four decimals.
- **Demo captions barely depend on the image** [V]:
  - flickr_0, 2 and 4 all start "A man is holding a baby in his arms…";
  - flickr_1 (people on a tower) became "A man in a white shirt … with a red, yellow, and blue flag."

## 3. The Q&A set (`val_cap3`, 1,986 conversations, 3,066 answer turns)

| Condition | `m2a_fmt`: CE | − own [95 % CI] | r6: CE | − own [95 % CI] |
|---|---|---|---|---|
| own | 0.728 | — | 4.114 | — |
| swapped | 0.770 | **+0.043 [+0.037, +0.049]** | 4.022 | **−0.095 [−0.134, −0.055]** |
| zeroed | 8.522 | +8.621 [+8.517, +8.725] | 8.522 | +4.885 [+4.803, +4.965] |
| no image | 8.457 | +8.799 [+8.686, +8.911] | 8.457 | +5.062 [+4.969, +5.156] |

**By turn kind** (swapped − own, bootstrap clustered by conversation):

| Kind | Turns | `m2a_fmt` own CE | `m2a_fmt` swapped − own | r6 own CE | r6 swapped − own |
|---|---|---|---|---|---|
| colour | 1,793 | 0.761 | +0.043 [+0.037, +0.051] | 4.041 | −0.117 [−0.159, −0.076] |
| count | 519 | 0.296 | +0.059 [+0.040, +0.077] | 4.794 | −0.059 [−0.198, +0.080] |
| other | 754 | 0.844 | +0.032 [+0.023, +0.040] | 3.964 | −0.145 [−0.241, −0.047] |

- **Paired per conversation, r6's (swapped − own) minus `m2a_fmt`'s:** −0.138 [−0.177, −0.098].

## Reading, by 0108's frozen rule
- **Rung 7 fails, and r6 does not show the larger swap gap on the Q&A set.** This is 0108's second reading: *the data is implicated on captions only; record it and plan again before Part B.* Part B does not start on this record.

## What the numbers say beyond the rule
- **[V] Even in distribution, `m2a_fmt` barely uses which image it sees.**
  - Swapping the image costs +0.043 nats on its own questions (+0.040 on captions), while removing it costs about 8.6.
  - Colours, the attribute a tower carries most plainly, cost the least to swap after "other".
  - So the projector signals that an image is present far more than what the image shows. This agrees with 0089: image and mismatched picks agreed on 83 % of colour items.
- **[I] The r6 Q&A cell cannot show image content through this measure. That is a flaw in 0108's design, not a finding about r6.**
  - r6 never learned the one-word answer format: its own CE is 4.1 nats against 0.73, on answers of a few tokens.
  - The loss is dominated by format, not content. A difference of ±0.1 on a base of 4 can't separate "knows the rug is blue" from not.
  - Its negative sign may mean its own image pulls the reader harder towards describing [I], but nothing here tests that.
  - 0108's second reading was written for exactly this case, and it holds: no conclusion about Q&A data from this cell.
- **[I] What is established:**
  - the same recipe gives +1.25 on captions when trained on captions, and +0.04 when trained on our Q&A data;
  - the feature cache is cleared;
  - so the training data (or its objective) is where the image's identity is lost.
  
  What this does not yet show is whether a captions-trained projector carries the content that M2a's questions need. A format-free measure on the Q&A items would show that.

## NOTES
- **The "untrained init" row on captions** differs between the two runs (gate 8.965, then 8.591). `Graft` builds the init `KimiProjector` from an unseeded random init when `init_file` is null. The row is reported only, never gated, but a fixed seed would make it reproducible. Proposed for the next package that touches the tool.
