# 0114: G2 and seeds 1–2 for the two-stage recipe; criteria frozen before the runs

- **Date:** 2026-12-21
- **Status:** accepted (owner, 2026-12-21, plan approved). Frozen before any run in this package.
- **Work package:** Phase 9, package 5
- **Branch:** `phase9-replicate`

## Context
- **0113:** captions first, then Q&A (`capqa`, seed 0), grounds the answers.
  - On colours: 0.842 against `m2a_fmt`'s 0.371; +0.543 over the best control.
  - Q&A swap gap: +0.75 against +0.04.
  - Caption vision is kept: +0.92.
- **Not settled:**
  - this is seed 0 of each stage only;
  - G2 (BLINK, 0086's frozen rule) has not been run on it. M2a failed G2 (0087, 0094).
- **0112's table:** two-stage becomes the baseline; plan seeds 1–2 and G2.

## Decision

### Order
Following 0086, **G2 on seed 0 is read first; if it fails, stop and ask the owner.** Then, for seeds 1 and 2, in order:
1. **Stage 1:** rung 6, trained, plus its caption check.
2. **Stage 2:** `capqa`, from that seed's rung 6.
3. **Evals:** G2, the format-free check and the cross-eval.

| Step | Box command |
|---|---|
| 1 | `STAGE=g2 PROJ=capqa` (seed 0) |
| 2 | `STAGE=train RUNG=6 SEED=N`, then `STAGE=eval RUNG=6 SEED=N` |
| 3 | `STAGE=capqa SEED=N` |
| 4 | `STAGE=g2`, `crossindist` and `crosseval`, each with `PROJ=capqa SEED=N` |

`training.seed` sets the projector init, the output-scale calibration draw and the batch order [V, `runner.py:87, 128`]. The data, the tower's features and every other field are those of 0107 and 0112.

### Frozen criteria
- **G2, per seed:** 0086 unchanged, applied to `capqa` seed N.
  - Items: BLINK's 793 val items, single-image tasks, scored by likelihood.
  - Comparison: image against the best of blank, mismatched and no-tokens.
  - Statistic: paired bootstrap (10,000 resamples, seed 0). **A seed passes if the lower bound is above 0. G2 passes when all three seeds pass.**
- **Format-free check, seeds 1 and 2:** 0112's criteria on 0088's colour items.
  - (a) image − best control: lower bound above 0.
  - (b) paired per-item image accuracy against `m2a_fmt` seed 0 (its only seed), bootstrapped by conversation: lower bound above 0.
- **Reading:**

| G2 | (a) and (b) on all three seeds | Reading | Next |
|---|---|---|---|
| seed 0 fails | — | The recipe grounds Q&A in distribution, not on BLINK. | Stop and ask the owner (0086). |
| all three pass | hold | **G2 passes**; the recipe is seed-robust. | Plan the merge to main and the export (0065). |
| seed 0 passes, seed 1 or 2 fails | — | G2 does not pass: not seed-robust. | Re-plan. |
| — | fail on seed 1 or 2 | 0113 is not seed-robust. | Re-plan. |

- **Reported, not gated:**
  - BLINK per task, with chance, Wilson intervals and McNemar (0086);
  - the paired per-item BLINK accuracy, `capqa` seed 0 minus `m2a_fmt` (0094's `items.jsonl`);
  - the held-out `val_cap3` loss with the image and with blank;
  - counts;
  - the Q&A swap gap per seed;
  - 0100's caption rule for each stage-1 and each stage-2 seed;
  - training curves.
- **A stage-1 seed that fails 0100's rule** is recorded, and its stage 2 still runs: the claim is about the recipe end to end.

### Code
`scripts/rtx/replicate.sh`:
- **`SEED`:**
  - accepts 0, 1 or 2; default 0;
  - is passed as `training.seed` to every stage;
  - replaces every hard-coded `seed0`: the resume check, `capqa`'s `start_from`, the staged projectors, and the bucket sources of `r6` and `capqa`;
  - `m2a_fmt` has seed 0 only, and asking for another seed stops the script.
- **`STAGE=g2`:**
  - runs `tools/g2_blink.py` (BLINK) for each projector in `PROJ`;
  - uses `val_cap3` for the held-out loss;
  - keeps the tool's exit status (0 only on a pass);
  - writes to `crosseval/crosseval_<p>/g2/seed<N>/`.
- **Verified locally** [V, stubbed `hf`/`git`/`uv`]:
  - at seed 0, the new script passes every stage the same arguments as the old one (plus `training.seed=0`);
  - at seeds 1 and 2, every path and `training.seed` follow the seed.
- **The Python tools are unchanged.** They already write `seed<N>` folders from `training.seed`.

## Open items
- **0115:** G2, seed 0.
- **0116:** seeds 1–2 and the G2 verdict.
- **[U] The `train_cap3` feature cache:** whether it is still on the box for seeds 1–2. If it isn't, `STAGE=capqa` rebuilds it (about 10 min [I]).
