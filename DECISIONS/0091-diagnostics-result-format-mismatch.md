# 0091: The diagnostics find a training/inference format mismatch: multi-turn rows train early answers without Qwen3's empty think block

- **Date:** 2026-12-18
- **Status:** accepted. Read against 0090's frozen flags; the next step is the owner's.
- **Work package:** Phase 8, package 3 (diagnostics)
- **Branch:** `phase7-m2a`

## Context
- **What ran:** `STAGE=diag bash train.sh` on the RTX box, 2026-12-18 22:08–22:18 UTC, commit 7dd329d.
- **Evidence:** [V] `hf://buckets/keypa/sightline-runs/m2a_train/overfit32/` (training record, `diagnostics/{run.json, summary.json, generations.jsonl}`).
- **Cost:** the overfit took 500 steps at 0.952 s/step; the diagnostics took 0.022 GPU-hours.

## Results

### Overfit
- Loss over the last 25 steps: **2.77e-6**, so it passes 0071's 0.2 rule.
- Gradient norm at the end: 1.3e-4.

### Flags (0090's frozen reading)
| Flag | Value | Evidence |
|---|---|---|
| feature bug | **raised** | raw pooled cosine across the 32 photos: mean 0.9969, min 0.9934 |
| colour lost in tower | **raised** | min raw pooled cosine among the five solid colours: 0.9985 |
| image used by overfit | **yes** | loss after training: correct 2.6e-6; swapped 2.23; white 2.29; black 2.40; noise 2.28; zeroed 10.30 |
| gradient bug | no | see below |

### Gradients
- **Projector gradient norms at init:** `fc1.weight` 96.7, `fc2.weight` 92.9, `fc2.bias` 4.13, `fc1.bias` 1.45, `norm.bias` 0.84, `norm.weight` 0.60.
- **After training:** all between 7e-7 and 8e-5. Every one is finite and non-zero.
- **The reader and the tower received no gradient.**

### Norms
- Visual token over text embedding: **1.26 at init, 2.06 after** (mean L2: text 0.88; visual 1.11, then 1.81).
- Within 0.1–10, so not flagged.

### Tower facts, read at runtime
- grid (1, 32, 32); 256 tokens; merge kernel 2×2; patch 14;
- width 4,608 = 4 × 1,152;
- the output is `encoder.final_layernorm`, then `tpool_patch_merger`;
- no CLS token; letterbox padding is encoded as grey patches.

### Greedy answers to the first question
With the correct image: **18 of 32 right.** This is on conversations trained to a loss of 2.6e-6.

## The finding: a format mismatch [V]
Qwen3's chat template with `enable_thinking=False` (Qwen/Qwen3-4B @ `1cfa9a72`) renders a whole conversation with `<think>\n\n</think>\n\n` **only before the last assistant answer**. Earlier answers have none. The generation prompt, which every evaluation uses (`reader.prompt_ids`), always ends in that empty block. Conversation 17890, rendered both ways:

```text
TRAIN: <|im_start|>user\n<IMG>What color is the rug in the mirror?<|im_end|>\n<|im_start|>assistant\nBlue.<|im_end|>\n<|im_start|>user\nHow many dogs …<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nTwo.<|im_end|>\n
INFER: <|im_start|>user\n<IMG>What color is the rug in the mirror?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

- **[V] Greedy accuracy splits exactly on this:**
  - **13 of 13** single-turn conversations are right; their answer was trained after the empty block, as inference asks.
  - Only **5 of 19** multi-turn first answers are right; those were trained without it.
- **[V] In the cap-3 training split:**
  - 46.3 % of conversations are multi-turn;
  - 80.6 % of those open with a colour question;
  - 32.1 % of them end with a "how many" question, often the appended count turn of 0076.
- **[I] This explains 0089's split:**
  - colour questions were mostly trained in the "no block" format, then evaluated in the "block" format;
  - count questions were more often trained as the last turn, in the evaluated format.
- **[I] G2 (0087) was evaluated in the "block" format throughout.** It measured a model whose earlier-turn answers had been trained in another format.
- **This is a bug in 0071's training path, not in the 0086 scoring rule.**
  - 0071's `conversation_text` uses the template as shipped.
  - The golden-string test pinned the single-turn render only, so it could not catch this.

## On the two cosine flags [I]
The frozen rule raises them, and they stand as recorded. But the same features let the overfit separate 32 images: swapping images raises the loss from 2.6e-6 to 2.23. So the features do differ per image.
- Mean-pooling LayerNorm outputs keeps a large component shared by every image, which can hold the pooled cosine above 0.99 while the tokens differ.
- Whether colour survives the tower is still **[U]**. Closing step: a centred check (features minus their mean across images, and per-token cosines). It costs no training and goes in the next package.

## Open items
- **[U] The fix and the rerun.** Owner. Two options were put to the owner.
  - Render every assistant turn with the empty block, as inference does, then retrain seed 0 and rerun G2 and the in-distribution check.
  - Or split multi-turn conversations into single-turn rows.

  Closing step: the owner's choice, in 0092.
- **[U] Colour in the tower:** the centred feature check.
