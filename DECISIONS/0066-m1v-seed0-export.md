# 0066: M1 seed 0 retrained with val selection: G1 PASS at step 1000; the export round-trips

- **Date:** 2026-12-07
- **Status:** accepted
- **Branch:** `phase5-export`

## Decision
The model the project ships is `exports/sightline-m1v-qwen3-1.7b-k3`:
- seed 0 of `configs/m1v_qwen3_k3.json`;
- the projector at step 1000, chosen by the rule frozen in 0065.

The export round-trips item for item. `sightline.vlm.SightlineVLM` loads it.

## Run (RTX PRO 6000, owner, 2026-12-07)
- **Record:** run `20261207T161813Z-ef1526a`, commit ef1526a, `experiments/m1v/seed0/`. [V]
  - The box cloned before 8bb2c77, which changed only DECISIONS/0065 and the probe output.
  - The record says `dirty: true`, most likely because of untracked run outputs [I].
- **Compute:** 0.775 GPU-hours, training and G1 together; peak GPU memory 14.5 GB; RSS 8.1 GB. [V]
- **Steps:**
  - selection stopped training at step 1500, after 5 scores without a new best;
  - the best was step 1000, with a val score of 0.950.

  So 1,500 of the 2,048 steps were used. [V]

### Val selection curve (240 items, mean exact match; train accuracy for comparison)

| Step | Val score | Val colour | Val shape | Val count | Train (64 items) |
|---|---|---|---|---|---|
| 100 | 0.321 | 0.525 | 0.000 | 0.438 | 0.74 / 0.77 / 1.0 |
| 200 | 0.367 | 0.838 | 0.088 | 0.175 | 0.84 / 1.0 / 1.0 |
| 300 | 0.717 | 0.925 | 0.613 | 0.613 | 1.0 |
| 400 | 0.800 | 0.975 | 0.425 | 1.000 | 1.0 |
| 500 | 0.858 | 1.000 | 0.575 | 1.000 | 1.0 |
| 600 | 0.875 | 1.000 | 0.638 | 0.988 | 1.0 |
| 700 | 0.867 | 1.000 | 0.600 | 1.000 | 1.0 |
| 800 | 0.775 | 0.938 | 0.475 | 0.913 | 1.0 |
| 900 | 0.913 | 0.988 | 0.775 | 0.975 | 1.0 |
| **1000** | **0.950** | 1.000 | 0.850 | 1.000 | 1.0 |
| 1100 | 0.938 | 1.000 | 0.813 | 1.000 | 1.0 |
| 1200 | 0.867 | 1.000 | 0.600 | 1.000 | 1.0 |
| 1300 | 0.838 | 1.000 | 0.550 | 0.963 | 1.0 |
| 1400 | 0.813 | 0.988 | 0.475 | 0.975 | 1.0 |
| 1500 | 0.813 | 0.975 | 0.463 | 1.000 | 1.0 |

The "Train" column is colour / shape / count; 1.0 means all three. [V]

## G1 at step 1000 (test split, plain reader, exact match): PASS [V]

| Task | Image | Blank | Mismatched | No tokens | Untrained | Chance | Vision minus best control (95% bootstrap) | McNemar p |
|---|---|---|---|---|---|---|---|---|
| Colour | 1.000 | 0.125 | 0.000 | 0.000 | 0.000 | 0.125 | +0.875 (0.846 to 0.902) | 2.8e-135 |
| Shape | 0.961 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | +0.961 (0.943 to 0.977) | 1.6e-148 |
| Count | 0.208 | 0.000 | 0.056 | 0.000 | 0.000 | 0.200 | +0.152 (0.118 to 0.186) | 1.3e-17 |

- **Per answer:**
  - shape: circle 0.84, every other shape 1.00;
  - count: 3 → 1.00, every other value 0.00 to 0.04.
- **Count is not shown.** Its score is chance. On "3" the model is always right, and on every other value it is almost never right [I].
- **Against the 2,048-step seed 0 (0062):**

  | Task | 0062, step 2,048 | This run, step 1000 |
  |---|---|---|
  | Colour | 0.869 | 1.000 |
  | Shape | 0.807 | 0.961 |
  | Count | 0.016 | 0.208 |

## Round trip (criterion frozen in 0065): PASS [V]
`tools/export.py --check` reloaded the model from the export alone, on the same GPU.
- Every item's correct/incorrect matched the run's `g1_raw` on all 1,524 items: colour 512, shape 512, count 500.
- Record: `experiments/m1v/seed0/export_check/` (0.037 GPU-hours).
- The projector's SHA-256 is `63a3d2fb…4fa9b1`. It is the same in the manifest and in the local copy.

## Consequences
- **Phase 5 is met.** `SightlineVLM.from_pretrained(dir).generate(image, prompt)` gives back what G1 measured.
- **The claim is unchanged:**
  - colour and shape are shown on 3 seeds (0062) and on this seed;
  - count is not.
- **Steps.** The 2,048-step schedule is not needed for colour and shape. On this seed, both test and val were better at step 1000 than the old seed 0 was at step 2,048. That is one seed, so it is not a rule [I].

## NOTES
- **[I] Val selection does not track count on test.** Val count was 0.96 to 1.0 from step 400 on; test count is 0.208. The val count question is a question, like train's; the test asks with a command. This confirms the concern in 0065. The count fix stays a separate pre-registered decision (0062 NOTES).
- **[I] Val shape oscillates (0.43 to 0.85) while train shape stays at 1.0.** The shape wording in val ("Which shape is shown?") transfers unevenly, and the transfer drifts after the train loss reaches about 0. Selection caught a peak. A different seed may peak elsewhere.
- **[U] Python version.** The box ran Python 3.13.11 (`run.json`). AGENTS.md says 3.12, and `pyproject.toml` allows 3.12 and later. Owner: project owner. Closing step: pin 3.12 in `.python-version`, or update AGENTS.md.
- **Not in git:** the export's weights (`*.safetensors` is ignored, as is `exports/`). The owner keeps the export, and publishing it on the hub is the owner's call.
