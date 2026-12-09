# 0069: The count fix works: count passes G1 on all three m1c seeds; m1c seed 0 replaces m1v as the shipped model

- **Date:** 2026-12-09
- **Status:** accepted
- **Branch:** `phase6-count`

## Decision
The pass rule frozen in 0068 holds [V]:
- **count** passes the per-task G1 criteria on all three seeds;
- **colour and shape** still pass on all three seeds.

So, as 0068 §3 requires, the shipped model is now `exports/sightline-m1c-qwen3-1.7b-k3`:
- seed 0 of `configs/m1c_qwen3_k3.json`, chosen by protocol order, not by score;
- the projector at step 300, chosen on val by the 0065 rule.

It replaces `exports/sightline-m1v-qwen3-1.7b-k3` (0066). The export round-trips item for item.

## Runs (RTX PRO 6000, owner, 2026-12-09)
- **Records:** `experiments/m1c/seed{0,1,2}/`, run `20261209T171916Z-1866e1e`, branch `phase6-count`, commit 1866e1e. [V]
  - Each record says `dirty: true`, most likely because of untracked run outputs, as in 0066 [I].
- **The three seeds ran at the same time** on one GPU. [V, owner]
  - Recorded GPU-hours: 1.169, 1.453 and 1.156; 3.78 in total. [V]
  - These overstate the cost. Each run's clock kept going while the GPU served the other two. Seed 0 alone took about 0.78 GPU-hours for 1,500 steps in 0066 [V], against 800 steps here [I].
  - Running together was also slightly slower overall than one after another: 3.73 s per step against 1.12 s alone [V, owner's logs].
- **Transfer:** the box synced the run records, the reports and the export to the public HF bucket `hf://buckets/keypa/sightline-runs`, and they were pulled from there. No archive was copied by hand. [V]

### Val selection (240 items, mean exact match)

| Seed | Curve, every 100 steps | Selected | Trained |
|---|---|---|---|
| 0 | 0.938, 0.883, **1.000**, 0.946, 0.942, 0.971, 0.992, 0.992 | step 300 | 800 |
| 1 | 0.642, 0.850, 0.783, 0.808, 0.838, 0.888, 0.817, 0.767, 0.763, 0.875, **0.900**, 0.871, 0.833, 0.771, 0.817, 0.796 | step 1100 | 1,600 |
| 2 | 0.787, 0.958, **1.000**, 1.000, 1.000, 1.000, 0.996, 1.000 | step 300 | 800 |

- In every case selection stopped training after 5 scores without a strictly greater best. [V]
- Seeds 0 and 2 peak at step 300, much earlier than m1v seed 0 (step 1000, 0066). [V] With the instruction, the reader stops spending early steps learning the answer form [I].

## G1 (test split, exact match): PASS on every seed [V]
Source: `reports/g1_m1c.md`, regenerated from these records; `tools/g1_report.py` exits 0.

| Seed | Task | Image | Blank | Mismatched | No tokens | Chance | Vision minus best control | Bootstrap lower bound | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Colour | 0.984 | 0.125 | 0.002 | 0.125 | 0.125 | +0.859 | +0.826 | 4.6e-126 |
| 0 | Shape | 0.982 | 0.250 | 0.000 | 0.000 | 0.250 | +0.732 | +0.693 | 2.6e-113 |
| 0 | Count | 0.582 | 0.200 | 0.122 | 0.000 | 0.200 | +0.382 | +0.340 | 6.4e-58 |
| 1 | Colour | 1.000 | 0.125 | 0.000 | 0.125 | 0.125 | +0.875 | +0.846 | 2.8e-135 |
| 1 | Shape | 1.000 | 0.250 | 0.000 | 0.000 | 0.250 | +0.750 | +0.711 | 5.1e-116 |
| 1 | Count | 0.618 | 0.200 | 0.100 | 0.000 | 0.200 | +0.418 | +0.346 | 6.4e-26 |
| 2 | Colour | 1.000 | 0.125 | 0.000 | 0.125 | 0.125 | +0.875 | +0.846 | 2.8e-135 |
| 2 | Shape | 0.982 | 0.250 | 0.000 | 0.000 | 0.250 | +0.732 | +0.693 | 2.6e-113 |
| 2 | Count | 0.778 | 0.200 | 0.052 | 0.000 | 0.200 | +0.578 | +0.532 | 3.7e-75 |

- **Against m1v seed 0** (0066): count rises from 0.208 (chance) to 0.582 on the same seed. Colour falls by 0.016 (1.000 to 0.984), and shape rises by 0.021 (0.961 to 0.982). [V]
- **The blank control now answers at exactly chance** on every task (0.125, 0.250, 0.200). Under the instruction, the blind reader gives one fixed short answer, which is right for one class in N. In m1v it gave text that matched nothing (0.000) [I]. The criteria allow this, because the controls are judged against chance.

### Count per answer (test, 100 items per answer) [V]

| Seed | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 0 | 1.00 | 0.33 | 0.58 | 1.00 | 0.00 |
| 1 | 1.00 | 0.09 | 1.00 | 1.00 | 0.00 |
| 2 | 0.90 | 1.00 | 1.00 | 0.99 | 0.00 |

- **"5" is 0.00 on every seed.** 0030 holds the count 5 out of train and val, so a projector that maps to the counts it was trained on cannot produce it [V, 0030]. Accuracy on 1 to 4 is therefore 0.73 for seed 0, 0.77 for seed 1 and 0.97 for seed 2 [V, from the table].
- **Seeds 0 and 1 confuse "2"** (0.33 and 0.09), and seed 0 also confuses "3" (0.58). `g1_raw` keeps only right and wrong, so what the model said instead is [U]. Owner: the project. Closing step: log the parsed predictions in `g1_raw` (NOTES).

## Export round trip (seed 0) [V]
- `tools/export.py configs/m1c_qwen3_k3.json --set training.seed=0 --out exports/sightline-m1c-qwen3-1.7b-k3` exported step 300.
- `--check` gives `identical: true` on all 1,524 items, with no differing item in any task. Accuracies are 0.984 / 0.982 / 0.582, the same as the run's G1. Record: `experiments/m1c/seed0/export_check/` (run `20261209T184144Z-1866e1e`, 0.04 GPU-hours).
- The model card states the instruction (0068). The weights stay out of git; the export is in the bucket under `exports/sightline-m1c-qwen3-1.7b-k3/`.

## NOTES
- **Seed 0 is the weakest count seed** (0.582 against 0.778 for seed 2). 0068 fixed seed 0 before the run, and that rule stands. Shipping seed 2 instead would be a new decision for the owner.
- **The count 5 held out** tests extrapolation, which a projector trained on 1 to 4 does not do here. Whether G1 count should keep a class that no training answer covers is a question for the owner before M2.
- **`g1_raw` keeps only booleans.** Logging the parsed prediction would make wrong-answer breakdowns possible without a rerun.
- **The G1 report title** still reads "M1b trained projector on held-out M1 data" for every root. It is cosmetic, but wrong for m1c.
- **GPU-hours under parallel runs** are wall-clock per run, so concurrent runs overstate cost. A run record could note the concurrency.
- **The bucket** `keypa/sightline-runs` is public and not versioned. The owner's write token should be revoked when it is no longer needed.
