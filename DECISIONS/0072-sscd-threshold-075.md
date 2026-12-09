# 0072: The SSCD copy threshold moves from 0.95 to 0.75: 0.95 missed 26 BLINK copies

- **Date:** 2026-12-09
- **Status:** accepted (owner, 2026-12-09)
- **Branch:** `phase7-m2a`
- **Supersedes:** 0046's SSCD threshold of 0.95, which 0047 and 0070 carried forward.

## Context
- **The first run** (Modal, 0070; `experiments/phase7/decontamination_report.json`, commit efe0019) found 50 of 19,962 corpus images at a cosine of 0.95 or more against BLINK, and none against MMMU-Pro [V].
- **Its best-score distribution** showed 26 more corpus images between 0.80 and 0.95 that were not excluded [V].

## Evidence (inspected 2026-12-09)
- **The weakest hit above 0.95** (0.955, COCO `000000151567`) is the same photo as its BLINK image [V, side by side].
- **All 26 images between 0.805 and 0.945 are the same photo as their BLINK match** [V, three contact sheets, owner and Claude].
  - BLINK has drawn red and green boxes labelled A and B on them. Most look like its object-localization task [I].
  - The re-encoding and the drawn boxes are what lower their SSCD score.
- **The best BLINK cosine per corpus image** [V]:

  | Range | Images |
  |---|---|
  | ≥ 0.95 | 50 |
  | 0.80–0.95 | 26 |
  | 0.70–0.80 | 0 |
  | 0.60–0.70 | 0 |
  | 0.50–0.60 | 4 |
  | 0.40–0.50 | 17 |
  | 0.30–0.40 | 230 |

- **The four highest scores below the gap (0.52–0.60) are not copies** [V, inspected]:
  - three show the same scene as their match but were taken separately (the same cat in another pose, another frame of the same girl);
  - the fourth is a different fruit-stall photo.
- **MMMU-Pro's best score is 0.324** [V].

## Decision
- **`SSCD_THRESHOLD = 0.75`,** in the middle of the empty band between 0.60 and 0.80.
- **Expected:** exactly the 76 copies are excluded, 0.4% of the corpus.
- **Separately taken shots of the same scene are kept.**
  - A benchmark item is a specific image, and a different photo of the same moment is not that image [I].
  - This is the only judgement call here, and it is named so it can be revisited.
- **A threshold changed after seeing the data is normally suspect.** This change makes the check stricter, not looser, which is the safe direction for contamination.
  - It is set from a gap in the distribution, not tuned to a result.
- **The run is repeated on Modal with the new threshold.** Its report replaces the 0.95 one under `experiments/phase7/`, and the 0.95 report stays in git history (efe0019).

## Result [V]
The Modal rerun at 0.75 is recorded in `experiments/phase7/decontamination_report.json` and `decontamination.jsonl`.
- **Flagged:** 76 of 19,962 corpus images, all against BLINK.
  - 0 are exact matches.
  - None are against MMMU-Pro.
  - They are exactly the 50 + 26 copies inspected above.
- **The best-score distribution is identical to the 0.95 run** to four decimals.
  - BLINK: max 0.9975, p99.9 0.9918; 76 images at or above 0.80, 59 at or above 0.90.
  - MMMU-Pro: max 0.3239.
- **The corpus embeddings' SHA-256 differs between the two runs:** `9db5ed5b…` and then `6d7966a2…`.
  - The scores agree, so this is GPU floating-point nondeterminism [I], not a change of input.
  - The bucket holds the second run's embeddings: `hf://buckets/keypa/sightline-runs/sscd/m2a_iter20k`.
- **`build_m2a.py manifest` excludes these 76 images** from every split (0063).
