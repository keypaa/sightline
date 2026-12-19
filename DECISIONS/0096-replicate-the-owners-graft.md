# 0096: Replicate the owner's working graft exactly inside sightline before changing anything

- **Date:** 2026-12-19
- **Status:** accepted (owner, 2026-12-19: "Replicate exactly first", "Their resize"; plan approved). Frozen before any run.
- **Work package:** Phase 9, package 1
- **Branch:** `phase9-replicate`

## Context
- **Our training side does not produce a projector the reader uses** (0087, 0094). The format fix tripled the in-distribution benefit, but G2 still fails.
- **The owner's snapshot (`graft_snapshot.zip`, `marimo-graft/REPRODUCTION.md`) works** [S, its own logs]. It uses the same K2.6 tower, a frozen Qwen3-8B, and a projector trained on 24,000 COCO captions:

  | Held-out (32 pairs) | Cross-entropy |
  |---|---|
  | own image | 2.03 |
  | swapped image | 3.40 (+1.37) |
  | zeroed, no image, text-only, untrained projector | 6.97–7.27 |

  Its scored captions separate the own image from all six controls (content-F1 0.395 against ≤ 0.037).
- **Its evaluation meets AGENTS.md's proof-of-vision rule** [I]:
  - every prompt is the same, so text alone scores at the language prior;
  - the image controls are reported.
- **The aim:** our code reproduces it first. Every later step towards our setup then changes one thing, and its effect is attributable.

## Decision: the recipe, matched to the snapshot [V, `graft/train_projector_v2.py`, `graft_lib.py`, `scripts/build_projector.py`, `runs/proj_qwen3_8b/args.json`]

| Part | Value |
|---|---|
| Reader | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, bf16, frozen, eval mode |
| Tower | K2.6 MoonViT, our pinned file `keypa/MoonViT-3D-K2.6-7eb5002f` (from `moonshotai/Kimi-K2.6` @ `7eb5002f6aadc958aed6a9177b7ed26bb94011bb`); last layer after `final_layernorm`, 2×2 concatenation (4,608) |
| Images | Kimi's own `navit_resize_image` (our vendored `vision_k25/media_utils.py`) with `in_patch_limit` 1024; no letterbox; zero padding bottom and right; (x/255 − 0.5)/0.5. **Per-image token counts.** |
| Projector (`kimi_mlp`) | LayerNorm(1152) on each of the 4 merged patches, flatten → Linear(4608, 4608) → GELU (exact) → Linear(4608, 4096); no output scale; fp32 parameters, input cast to fp32, no autocast |
| Init (paper Eq. 4) | Kimi's `mm_projector.pre_norm` and `proj.0` as they are. `fc2 = W·proj.2.weight`, `b = W·proj.2.bias + c`. (W, c) is the least-squares fit, with an intercept, from Kimi's `embed_tokens` rows to Qwen3-8B's, over the shared vocabulary: tiktoken bytes → `bytes_to_unicode` surface forms, intersected with Qwen's `get_vocab()`, first id kept. Normal equations + 1e-6·I in fp32; stored as bf16, as theirs is. |
| Prompt | `<|im_start|>user\n<|vision_start|>` + N × `<|image_pad|>` + `<|vision_end|>Describe this image in one sentence.<|im_end|>\n<|im_start|>assistant\n`, then the caption and `<|im_end|>` (supervised); built from pieces tokenised without special tokens added, as theirs is |
| Data | `lmms-lab/COCO-Caption`, split `val`, revision pinned when fetched and recorded in the run record. Train on images [200, 40,200) × 5 captions, shuffled with seed 0. Val images [0, 200); their in-training val loss (val pairs 8–39) is not ported, see Implementation. **Held-out gate set** (their `heldout_pairs`, `notebook.py`): caption 0 of each val image; keep the visual-token count shared by most of them; take the first 32 images with that count. |
| Optimiser | AdamW, betas (0.9, 0.95), weight decay 0, LR 3e-4, warmup 100, cosine to 10 % over a 5,000-step horizon, stopped at 1,500; batch 16, no accumulation; global-norm clip 1.0 |
| Tower at train time | run online under `no_grad`, one image at a time, as theirs does; no feature cache |
| Seed | 0 (theirs was unseeded; its own re-run moved held-out loss 2.11 → 2.21) |

### Deviations from AGENTS.md's fixed design, scoped to this config only
1. **The prompt is hand-built** with vision markers and no think block, not the reader's own template. The template stays the default for every other config.
2. **Visual tokens vary per image,** so N is derived per image from `grid_thw`, not fixed per tower.

Neither changes any existing config or result.

### No new dependency
- `tiktoken.model` is base64 + rank text, parsed directly.
- `bytes_to_unicode` comes from `transformers`.
- Parquet is read with `pyarrow`, already a dependency.

### Storage (owner rule)
- The Kimi `embed_tokens` tensor (2.19 GB, range-requested from shard 62) and the fitted init live on the box and in `hf://buckets/keypa/sightline-runs/replicate/`, **never on this machine.**

## Frozen gates
1. **Init (record 0097):**
   - shared tokens = 95,367;
   - relative MSE in [0.77, 0.89] and within ±0.01 of 0.7814;
   - mean cosine in [0.36, 0.50] and within ±0.01 of 0.4633.
2. **Replication (record 0098),** on the 32 held-out pairs. The measure is one cross-entropy per condition, averaged over every caption token of the 32 rows (their `image_dependence`: one batched loss). Swapped means each image's caption against the **next** image's visual tokens, cyclically within the 32, which share one token count, so the swap is exact. The conditions:
   - own image in [1.8, 2.4];
   - swapped (the next image's tokens) − own ≥ +1.0;
   - zeroed, no image (no slots) and text-only each ≥ own + 3.0.

   **All must hold.**
3. **Reported, not gated:**
   - the same conditions, plus the untrained init, per row on every val image with that token count and all 5 of its captions. Paired bootstrap CIs (10,000 resamples, seed 0, clustered by image, `evaluate.paired_bootstrap(groups=)`);
   - greedy captions (40 tokens, repetition penalty 1.1, as theirs) on their 5 Flickr30k demo images;
   - the training curve.

### What follows each outcome
- **If gate 2 holds:** the next package moves towards our setup one variable at a time, measured with the same controls. The proposed order:
  1. Qwen3-4B;
  2. letterbox;
  3. random init;
  4. our Q&A data;
  5. the chat template.
- **If it fails:** the port is diffed against the snapshot module by module before anything else.

## Implementation (written before the first run)
- **Code:** `alignment.py` (vocabulary, fit, fold); `projector.KimiProjector`; `TowerConfig.canvas = null` and `in_patch_limit`; `ReaderConfig.prompt_format = "vision_markers"`; `backbone.splice_ragged` and `Batch.counts`; `data/coco_captions.py` (online batches, images decoded one batch ahead in threads); `TrainingConfig.schedule_steps` and `min_lr_ratio`; `image_dependence.py`. Config: `configs/replicate_qwen3-8b_k26.json`.
- **Tools:** `build_alignment_init.py`, `build_coco_captions.py`, `image_dependence.py`; box stages in `scripts/rtx/replicate.sh` (init, data, smoke, train, eval). A script of its own rather than more stages in `train.sh`, so the M2a script stays as it was.
- **Pins:** `lmms-lab/COCO-Caption` @ `c3213b54e173ae86517d481de17f31439d6f8c72`; `lmms-lab/flickr30k` @ `765d117f3eec816f2bfdc2d73ebb50a6f77b86a4` for the 5 demo images (the first 5 distinct `img_id` rows of test, re-saved as JPEG 95, as theirs).
- **Checked against the vendored source** [V]: K2.6's `projector_hidden_act` is `gelu` and `projector_ln_eps` 1e-5 (`vision_k25/config.json`); a 640×428 image gets the grid Kimi's own `navit_resize_image` computes (`tests/unit/test_vision.py`).
- **Not ported:** the in-training val loss on val pairs 8–39. The run reports the training loss; gate 2 is the held-out measure.
- **"No image"** keeps `<|vision_start|><|vision_end|>` with no slots between them; **text-only** drops the vision block. Both as their `build_input_ids` and `_pack_text`.
