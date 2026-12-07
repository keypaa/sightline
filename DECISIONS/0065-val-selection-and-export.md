# 0065: Retrain one seed with checkpoint selection on val, and export it as a model that sees

- **Date:** 2026-12-07
- **Status:** accepted. The rule was frozen before any run used it.
- **Branch:** `phase5-export`

## Context
- The M1 projectors from 0062 were lost with the RTX box. The owner chose to retrain one seed (2026-12-07).
- The owner also asked whether 2,048 steps are needed. The records cannot answer that:
  - The periodic exact match (`FixedEval`, `m1b_acc`) scores 64 **training** examples.
  - It reaches 1.0 on every task by step 200, and the loss is about 0 by step 430 [V, `experiments/m1/seed*/metrics.jsonl`].
  - Held-out accuracy was measured only once, at step 2,048.
- Count transfer varied by seed (0062). Over-training may hurt it [I].

## Decision

### 1. Checkpoint selection on val (`sightline.selection`)
Set by `configs/m1v_qwen3_k3.json`. It is the M1 recipe (0056, 0058) with these changes:
- `run_name: "m1v"`;
- `eval.every: 100`;
- `eval.select_split: "val"`, `eval.select_size: 240`, `eval.patience: 5`;
- tower hub pins (section 4).

The rule:
- **Subset.** 240 val examples, 80 per task. Within a task, the examples rotate through the answers in a seeded order (seed 0). Encoded once.
  - The val split is template 1. Train is template 0 and test is template 2. The val images are disjoint from train (a test checks the image hashes).
- **Score.** Mean exact match over the three tasks, the same greedy decoding and parser as G1, and the plain reader.
- **Best.** A strictly greater score saves `artifacts/m1v/seed<N>/best.pt`: the projector and its step. Ties keep the earlier step.
- **Stop.** Training stops after 5 scores in a row with no new best, or at `max_steps` (2,048), whichever comes first.
  - The warmup-cosine schedule is still laid out over 2,048 steps. Stopping early leaves the LR higher than at the end of a full run. This is accepted, not tuned.
- **Then.** `select_result` (trained steps, selected step, the whole curve) goes to `metrics.jsonl`. G1 runs on `best.pt`; `--mode eval` also uses `best.pt` when selection is on.
- **Train curve kept.** `FixedEval` still runs every 100 steps, so the train and val curves can be compared.
- **Resume.** Not supported while selecting: the selector state is not checkpointed. A crashed run is rerun from scratch (about 40 minutes).
- **Guards.** Selection on `test` is refused by the config.
- **M1 unchanged.** `select_split: null`, the default, leaves the M1 path unchanged. `configs/m1_qwen3_k3.json` only gains the new keys at their defaults; the shipped-config round-trip test requires every key to be listed.

### 2. Eval mode keeps the training record (closes the [U] in 0062 NOTES)
`--mode eval` writes `run.json` and `metrics.jsonl` under `experiments/<run>/seed<N>/eval/`. A test checks that the training `run.json` is byte-identical after an eval run.

### 3. Export format `sightline-export-1` (`sightline.export`, `tools/export.py`)
An export is a directory:
- `projector.safetensors`: fp32, including `output_scale`.
- `sightline.json`:
  - the format;
  - the run's own config from its `run.json`;
  - the runtime facts;
  - the projector's SHA-256, step and shapes;
  - the source run id, commit, seed and GPU-hours;
  - the selection result;
  - the G1 report with each item's correct/incorrect.
- `README.md`: the model card, rendered from `sightline.json` only.

The reader and the tower are never copied.

`SightlineVLM.from_pretrained(dir)` rebuilds the model:
- the reader by revision and the tower by its pins;
- the projector after checking its SHA-256, loaded strictly.

`generate(image, prompt)` calls `generate_with_image`. `g1.Answerer.with_image` now calls the same helper, so the shipped model answers exactly as it was evaluated.

### 4. Tower weights fetch themselves (closes the [U] in 0061)
`TowerConfig` gains `hub_repo`, `hub_revision` and `sha256`. If the local weights file is missing:
- the file of the same name is fetched from the hub at that revision;
- its SHA-256 must match, or loading fails.

The m1v pins:
- `keypa/MoonViT-V2-K3-f831ab66` at `a62a3622248bc80e0c52504d459dd7918e66d072`;
- `k3_vision_f831ab66.safetensors`, SHA-256 `061ef2cd…858fb`;
- checked against the hub's LFS metadata on 2026-12-07 and equal to `docs/manifests/` [V].

`huggingface-hub` is already a declared dependency (`pyproject.toml`, 1.25.1), so nothing new is added.

### 5. Acceptance: the round trip (criterion frozen now)
1. `tools/export.py --check <dir>` reloads the model from the export alone.
2. It answers the run's evaluation split through `SightlineVLM.generate`, with G1's token limit and parser.
3. It compares each item with the run's `g1_raw`.
4. **Pass:** every item's correct/incorrect is identical, on every task, with the same item counts. It runs on the GPU that trained the model.
5. It writes a run record under `experiments/m1v/seed<N>/export_check/`.

### 6. Which seed
Seed 0, because it comes first in the protocol (seeds 0, 1, 2), not because of any result. It was also the weakest seed in 0062.

One seed is a product, not a G1 sign-off. The model card says so and points to 0062.

## Verification
- **Unit tests:**
  - `test_selection`: rule, patience, balance, val disjoint from train, config guards;
  - `test_runner`: selection end to end, best step evaluated, eval record kept, resume refused;
  - `test_export`: tensors byte-identical after export and load, config equal, missing or wrong-shape tensor refused, hash mismatch refused, model answers equal to `Answerer.with_image`, tower hub fallback and hash check.
- `ruff` is clean and `test_repo_limits` passes.
- **No-regression probe** (Modal A10G, commit af5ce51, `configs/m1_qwen3_k3.json`, seed 0, micro-batch 8, no speed switches; `experiments/phase5/regression_probe.txt`):
  - step-1 loss 21.232345581054688, bit-identical to phases 1–3 [V];
  - median step 6.368 s against 6.273 s in phase 3, +1.5%, within the 3% bound [V].
  - From step 2 the losses vary between runs, as in every earlier probe. Step 2 was 19.810, 19.830, 19.829 and 19.838 in phases 1–3, and is 19.790 now [V]. The likely cause is non-deterministic GPU reductions in the backward pass [I]. Probe mode does not use any code changed here except the trainer's stop flag, which is always false in this mode [V].

## NOTES
- **[I] Val selection may not track count on test.** The val count question ("How many shapes do you see?") is a question, like train's. The test question ("Count the shapes.") is a command. A count score that is good on val may not carry over to test. The count fix is a separate pre-registered decision (0062 NOTES).
- **Not in scope:** publishing the export to the hub. The owner decides after the round trip.
