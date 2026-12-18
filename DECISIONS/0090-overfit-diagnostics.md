# 0090: Pipeline diagnostics on a fresh 32-conversation overfit: image ablations, norms, gradients, feature variation, tokens

- **Date:** 2026-12-18
- **Status:** accepted (owner, 2026-12-18, plan approved). The reading below is frozen before the run.
- **Work package:** Phase 8, package 3 (diagnostics)
- **Branch:** `phase7-m2a`

## Context
- **G2 failed on seed 0** (0087).
- **In distribution, the image helped counts but not colours** (0089): with the real photo or another conversation's photo, the model picks the same colour for 83.2 % of items.
- **The owner asked for these checks** (2026-12-18):
  - the overfit checkpoint scored with the correct, blank and swapped image (loss and greedy outputs);
  - the norm of text embeddings against the projector's output, at init and after;
  - gradient norms per module;
  - the pairwise cosine of pooled tower features (above 0.99 means a bug);
  - the visual token count, the tower layer, and any CLS or padding tokens.
- **The 0071 overfit ran on Modal,** and its checkpoint was not kept; only `experiments/m2a_overfit/seed0/metrics.jsonl` is in git [V].
- **Facts from the code** [V], which the run reports again at runtime:
  - **Tower output:** `MoonViT3dPretrainedModel.forward` (`vision_k25/modeling_k25_vision.py:671`) returns the last encoder block after `final_layernorm`, merged 2×2 by `tpool_patch_merger`.
  - **Shape:** `VisionTower.encode` flattens each merged token to 4 × 1152 = 4,608. A 448 canvas gives 256 tokens.
  - **No CLS token** in the code. Letterbox padding is grey `PAD_COLOUR`, so padding regions become ordinary patch tokens.
  - **Projector:** LayerNorm(4608) → Linear(4608, 4608) → GELU → Linear(4608, 2560), times `output_scale`. That is a buffer, set once by `calibrate_output_scale` to the RMS of the reader's whole embedding table, and never trained.

## Decision

### The overfit
- **Data:** the first 32 conversations of `split_train_cap3`, in file order (`data.limit=32`). The images are already staged on the box.
- **Settings:** 0071's, unchanged: seed 0, LR 3e-5, global batch 32, micro-batch 8, warmup 50, 500 steps. `run_name=m2a_overfit32`.
- **Pass:** 0071's 0.2 threshold.
  - It is applied to the run record's `mean_loss_last_window`, a **25-step** window (`runner.SUMMARY_WINDOW`).
  - 0071 wrote "last 50", but its recorded 1.16e-5 came from that same 25-step window [V, `experiments/m2a_overfit/seed0/metrics.jsonl`]. The same field is used here, so the two runs compare like for like.

### The diagnostics
"Init" is the projector as `Session.trainer` builds it (seed 0, calibrated); "after" is the step-500 checkpoint. The projector runs in fp32 for evaluation, as in G1 and G2.

1. **Conditions on the 32.** The mean answer loss per conversation over every assistant turn, then averaged; and the greedy answer to each first question (16 new tokens). Measured with:
   - the correct image;
   - white, black, and uniform-noise (seed 0) canvases;
   - zeroed tower features;
   - another conversation's image (a seeded derangement, seed 0).

   This is done after training. The losses are also reported at init.
2. **Norm ratio:** the mean L2 norm of the reader embeddings of the 32 rows' text tokens (every non-placeholder id), against the mean L2 norm of the projector output per visual token. At init and after.
3. **Gradients:** one backward pass over all 32 conversations (`Trainer._accumulate`), at init and after.
   - The L2 norm of each projector parameter's gradient.
   - Every reader and tower parameter must have no gradient.
4. **Feature variation:** the mean pairwise cosine (off-diagonal) of the mean-pooled tokens, at four points: the raw tower output, after the projector's LayerNorm, the projector output at init, and the projector output after.
   - Measured across the 32 photos.
   - Also across five solid canvases (red, green, blue, white, black), where the minimum pairwise cosine is reported too.
5. **Tokens:** the grid from the processor, the token count, the merge kernel, the hidden size and width, and the module whose output is used, read from the loaded tower.

### Reading, frozen
| Flag | Raised when |
|---|---|
| **feature bug** | the raw pooled cosine across the 32 photos is above 0.99 |
| **colour lost in the tower** | the minimum raw pooled cosine among the five colours is above 0.99 |
| **image used by the overfit** | after training, the correct image's loss is at least 10× lower than both the swapped image's and the lowest blank-type loss (white, black, noise, zeroed) |
| **gradient bug** | any projector gradient norm is zero or non-finite, or any reader or tower parameter has a gradient |

- **Norm ratio:** reported, not thresholded. A ratio outside 0.1–10 is noted as a likely cause.
- **Whatever the flags,** the owner chooses the next step, recorded in 0091.

## Implementation
- `src/sightline/diagnostics.py`: pairwise cosine, the derangement, gradient norms, and the frozen reading.
- `tools/diagnose_overfit.py`: writes `experiments/m2a_overfit32/diagnostics/{run.json, metrics.jsonl, summary.json, generations.jsonl}`.
- `scripts/rtx/train.sh STAGE=diag`: trains the overfit unless its checkpoint is in the bucket, then runs the diagnostics. Results sync to `m2a_train/overfit32/`.

## Open items
- **[U] The result.** Closing step: the box run, recorded in 0091.
