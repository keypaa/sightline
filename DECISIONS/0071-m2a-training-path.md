# 0071: The M2a training path: letterboxed photos, one row per conversation, cached tower features

- **Date:** 2026-12-09
- **Status:** accepted. The overfit pass rule (§7) was frozen before any M2a run.
- **Branch:** `phase7-m2a`

## Context
Before Phase 7, training handled single-turn synthetic data only (plan approved 2026-12-09):
- one user turn per row;
- the loss on one answer at the end of the row;
- one token count for every image;
- every feature held in memory.

M2a trains on 2–3-turn conversations about COCO photos of native sizes with Qwen3-4B and the K2.6 tower (project document §8.2).

## Decision

### 1. Photos are letterboxed onto the 448 canvas
- `vision.letterbox`: resize (bicubic) so the long side is 448, then centre the image on a 448 × 448 square of `PAD_COLOUR = (128, 128, 128)`.
  - That colour is the towers' normalisation mean, 0.5, so the padding is close to zero after normalisation [V, both `preprocessor_config.json`].
- `VisionTower.preprocess` applies it to every image, so training, G1 and `SightlineVLM` see the same input.
- **A canvas-sized image is returned unchanged.** M1, G0 and the G1 blank control are untouched; a test pins this.
- **Why letterbox:** every photo then gives 256 tokens (§209 fixes the token count until M3) [V, tests on K3 and K2.6 for 640 × 480 and 480 × 640]. A centre crop would cut off objects the questions are about [I].

### 2. One row per conversation, the loss on every assistant turn (owner, 2026-12-09)
- **`Reader.conversation_ids(messages, n_visual)`:**
  - renders the whole conversation once through the reader's own template, with thinking off;
  - the placeholders open the first user turn;
  - the template's trailing newline is dropped, so the row ends on the last end token, like an M1 row.
- **Labels:** each assistant turn's content plus its `<|im_end|>`; everything else is ignored.
  - Each piece is tokenized on its own, as M1 tokenizes a prompt and its answer.
  - Each target is anchored after its assistant header, so a question whose text ends like an answer cannot be mistaken for one.
- **Qwen3's template** [V, rendered with the pinned tokenizer]:
  - it puts the empty `<think>\n\n</think>\n\n` block only before the **last** assistant turn;
  - generation always adds it.
  - So the last turn trains exactly as generation sees it (a test pins the prefix token for token). Earlier turns train without the block. The owner chose this, Baseten's single-sequence shape, over one row per turn, which costs about 2.3 times the compute.
- **Golden string:** `tests/unit/golden/qwen3-1p7b_conversation.txt`, SHA-256 `b32c7995…fb82350`.
- **Qwen3-4B's tokenizer files are byte-identical to the 1.7B's** at the pinned revisions [V, SHA-256 checked 2026-12-09]:
  - `tokenizer_config.json`: `d5d09f07…`;
  - `tokenizer.json`: `aeb13307…`.

  So the golden strings hold for the 4B.

### 3. Trimming keeps mid-row supervision
- `objective.supervised_span`: for each row, the positions from its first supervised label to the end; the maximum over the rows.
  - `merge` and the trainer's fallback both use it.
  - `logits_to_keep` is that span plus one.
- **For an M1 row it is the same number as before,** because the answer ends the row.
- **Tests:**
  - trimmed and untrimmed training give the same loss on rows with a mid-row turn;
  - M1's batches are unchanged.

### 4. Tower features are cached on disk
- **`sightline.feature_cache.FeatureCache`:**
  - safetensors shards of `(n, tokens, width)`;
  - `index.json` with the tower key (name, revision, canvas, dtype) and `sha256 → [shard, row]`.
- **Build behaviour:**
  - the index is written last, so an interrupted build leaves no index and is rebuilt;
  - a cache from another key is refused;
  - an image missing from the cache is an error.
- **Reads** are memory-mapped (`safe_open`), and rows come back bit-identical [V, test].
- **One cache per split and limit:** `artifacts/features/<split>` or `<split>-first<N>`.
- **Why:** the tower is frozen and deterministic. Encoding once removes it from every step and keeps about 38 GB of K2.6 features (16k × 256 × 4,608 × 2 bytes) out of memory [I].

### 5. Data: `data.name = "m2a_coco"`
- `sightline.data.conversations`:
  - `load_split` reads `split_<split>.jsonl` (the files `build_m2a.py manifest` writes) in file order, optionally the first `data.limit` rows;
  - each image is checked against its manifest SHA-256 before encoding.
- `ConversationBatches` builds micro-batches on demand. The order is a shuffle seeded by `training.seed`.
- **New `DataConfig` keys:** `root`, `images_dir`, `features_dir`, `split` and `limit`. Every shipped config lists them at their defaults, so the M1 configs are unchanged in effect.
- **`_after_training` with `eval.after_train` false** now records the loss summary before touching an evaluation split, because M2a has none until Phase 8. M1's behaviour is unchanged.

### 6. Config: `configs/m2a_qwen3-4b_k26.json`
- **Reader:** `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c` [V, hub API, 2026-12-09]: hidden size 2,560, 36 layers, tied embeddings.
- **Tower:** `k26` at `7eb5002f…`, using the extracted weights from wp6.
- **Projector:** mlp2.
- **Training:**
  - LR 3e-5, global batch 32 and 500 steps: the G0 settings, for the smoke and the overfit only. Phase 8 sweeps the LR.
  - No speed switches: `compile_reader` has not been checked against fp32 on the 4B (0058).
- **Eval:** off (`after_train: false`, no selection). G2 is Phase 8.

### 7. Phase 7 overfit pass rule (frozen before the run)
- **Data:** the first 32 parsed conversations of `experiments/m2a_iter20k/conversations.jsonl`, written by `tools/m2a_smoke_split.py` to `artifacts/m2a_smoke`. That is plumbing data: it was chosen before the 0049 gate and the manifest split, and it is not evidence for G2.
- **Run:** seed 0 on Modal, with the config above plus:
  ```text
  data.root=artifacts/m2a_smoke data.images_dir=artifacts/m2a_smoke/images data.limit=32
  ```
- **Pass:** the mean training loss over the last 50 steps is below 0.2 within 500 steps.
- **Fail:** the multi-turn path is suspected and is debugged before Phase 8.
- **One seed is exploratory** (§9.2). This tests the plumbing, not a claim about vision.

## Verification
- **Unit tests** [V]:
  - `test_vision` (letterbox), `test_reader_conversation`, `test_feature_cache`, `test_m2a_coco_data`;
  - additions to `test_train`, `test_batches` and `test_runner`.
  - `ruff` and `test_repo_limits` are clean.
  - The only failure is the existing `test_text_only_forward_smoke`: this machine's Qwen3 snapshot has no weight shards.
- **Still to run before Phase 8** (results go in DECISIONS/0072):
  - the M1 regression probe;
  - the m2a smoke probe;
  - the overfit.

## NOTES
- **K2.6 weights on the RTX box:** they have no hub copy, unlike K3's `keypa/MoonViT-V2-K3-f831ab66` (0065), so Phase 8 needs an upload or the extraction run there.
- **Run-record label:** a training run's record says "training + G1 evaluation" even when evaluation is off.
- **Short answers:** the 20k corpus's answers are short (median 6 characters) [V]. Whether that is Baseten's data style is the Phase 8 question raised in the plan.
