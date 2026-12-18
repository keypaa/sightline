# 0083: M2a training on the RTX box: cap-3 corpus, K2.6 from the hub, a frozen LR rule, then 1,500 steps

- **Date:** 2026-12-18
- **Status:** accepted (owner, 2026-12-18, plan approved). The LR rule is frozen before the sweep runs.
- **Work package:** Phase 8, package 1 (training). The G2 evaluation is package 2.
- **Branch:** `phase7-m2a`
- **Supersedes:** 0071's NOTE "K2.6 weights on the RTX box: they have no hub copy…". The copy has existed since 0029 (2026-11-15); see Context. 0071 is otherwise unchanged.

## Context
- **The M2a data gate is closed** (0082). The corpus is the cap-3 split (0079).
- **The owner chose training first** (2026-12-18). G2's evaluation (BLINK scored by likelihood, image-ablation controls, MMMU-Pro secondary) is built next, and its thresholds are frozen before any evaluation runs.
- **The training path is 0071's,** and its 32-conversation overfit passed (909d2b4).
- **K2.6 is already public** (0029) [V, hub API, 2026-12-18]:
  - repo `keypa/MoonViT-3D-K2.6-7eb5002f`, revision `6e7ab72afe4d8bd00ecbb18522b4a22eb371fe31`;
  - file `k26_vision_7eb5002f.safetensors`, 942,326,464 bytes, SHA-256 `ca1eeae268857ad13b2212d7781e5aa38fe13987a4a43c808b6487694bde4132`, equal to the local copy.
  - 0071's NOTE that it had no hub copy was wrong.

## Decision
- **Config `configs/m2a_qwen3-4b_k26.json`:**
  - `data.split = "train_cap3"`: all 15,883 training conversations;
  - `tower.hub_repo`, `tower.hub_revision` and `tower.sha256` as above. `vision.tower_weights` fetches the file when it is missing and checks the hash;
  - `training.save_every = 250`;
  - `training.sweep_lrs = [1e-5, 3e-5, 1e-4, 3e-4]`.
  - Everything else stays at 0071's values: global batch 32, micro-batch 8, warmup 50, no speed switches (`compile_reader` has not passed 0058's fp32 check on the 4B).
- **The checkpoint** (`artifacts/m2a/seed0/projector.pt`) is overwritten every 250 steps, so a stopped run can resume. The final projector is the one evaluated.
- **The LR sweep:** seed 0, 200 steps per LR (`--set training.max_steps=200`), training loss only. The rule is 0056's, frozen here:
  1. Reject an LR if any logged loss is non-finite, or its mean loss over the last 25 steps is above 1.0.
  2. Among the rest, take the LR with the lowest last-25 mean.
  3. If a smaller LR's last-25 mean is within 1.5× of that value, take the smallest such LR instead.
  4. If every LR is rejected, stop and ask the owner. The grid is not widened silently.
  - Like 0056, this rule sees training loss only, so it can't tell memorising from generalising. G2 checks that.
- **The full run:** seed 0 at the chosen LR, **1,500 steps** (about 3 epochs).
  - [U] Baseten's epoch count is unknown. Three epochs is a starting budget, not a claim about the recipe.
  - Seeds 1 and 2 train only after G2 is read on seed 0, as M1 did.
- **The route:** `scripts/rtx/train.sh`, synced to `hf://buckets/keypa/sightline-runs/rtx/`, run on the box in three stages:
  - `smoke`: probe, 64 conversations;
  - `sweep`;
  - `train`.
  - Run records, metrics and the projector are synced to `hf://buckets/keypa/sightline-runs/m2a_train/`. No weights go to git.
- **The feature cache** is built on the box (`artifacts/features/train_cap3`, about 37 GB [I]) and reused by every stage.

## Acceptance
- **Smoke:**
  - the probe finishes with finite losses;
  - the tower hash is accepted;
  - the run record reaches the bucket.
- **Sweep:** four rows. The rule above names the LR, which is recorded in 0084.
- **Full run:** 1,500 steps with finite losses and a run record. G2's loss criterion ("order of 0.2") is read with the evaluation.

## Open items
- **[U] Step time on the box for the 4B.** Closing step: the smoke probe.
- **[U] Disk space for the feature cache.** Closing step: the sweep's cache build.
