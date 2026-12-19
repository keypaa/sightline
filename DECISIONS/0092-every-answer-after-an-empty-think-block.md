# 0092: Every assistant turn is trained after an empty think block, as inference prompts it; retrain seed 0 and re-evaluate

- **Date:** 2026-12-19
- **Status:** accepted (owner, 2026-12-18 and 2026-12-19, plan approved). Frozen before any run.
- **Work package:** Phase 8, package 4
- **Branch:** `phase7-m2a`
- **Supersedes:** 0071's rendering of multi-turn rows (one `apply_chat_template` call over the whole conversation). Everything else in 0071 stands.

## Context
- **The bug** (0091) [V]: with `enable_thinking=False`, Qwen3's template writes `<think>\n\n</think>\n\n` only before the **last** assistant answer. Every generation prompt (`reader.prompt_ids`) ends with it.
  - Earlier answers of multi-turn rows were therefore trained in a format that no evaluation and no inference ever uses.
  - On the overfit, greedy first answers were 13/13 right for single-turn rows and 5/19 for multi-turn rows.
- **The golden string** `tests/unit/golden/qwen3-1p7b_conversation.txt` pinned this behaviour as correct: "White." without the block, "Seven." with it.
- **Owner's choice (2026-12-18):** an empty block before every answer, keeping one row per conversation.

## Decision

### Rendering
- **Each turn k** is the reader's own template applied to that user message alone, with `add_generation_prompt=True` and `enable_thinking=False`. It is followed by the answer, the end token and "\n".
- **The turns are concatenated,** and the final "\n" is dropped, as before.
- **The placeholders open the first user turn,** as before.
- **What this guarantees:**
  - every answer follows exactly the generation prompt that inference builds for its question;
  - the first turn's prefix equals `reader.render(user_content)` byte for byte;
  - **single-turn rows are unchanged,** so M1, G0 and every single-turn M2a row render as before.
- **[I] Caveat:** later turns see the earlier turns with their empty blocks kept. That is not how the template renders history, so a multi-turn chat built by the template sees a slightly different history. Every evaluation in this project is single-turn.

### Runs
- **Retrain seed 0** under 0083 at **LR 1e-4** (0084), 1,500 steps, with `run_name=m2a_fmt`, so 0085's run stays intact.
  - [I] The LR is reused without a new sweep: the fix changes how earlier answers are formatted, not the data or the objective.
- **Re-evaluate with the frozen rules, unchanged:** G2 (0086) and the in-distribution check (0088).
  - These are new runs and are recorded as such. 0087's seed-0 failure stays in the record.
  - G2 still needs all three seeds; seeds 1 and 2 train only if this seed-0 run passes.
- **Re-run the 0090 diagnostics** on a fresh overfit trained with the fix (`run_name=m2a_overfit32_fmt`). Two measures are added, reported but not gated (the 0091 follow-up):
  - the **centred** pooled cosine: features minus their mean across images;
  - the **mean per-token cosine** between images.

  Both are taken for the 32 photos and for the five colours.
- **Fix check, frozen:** with the correct image, **at least 31 of 32** greedy first answers match the expected answer, multi-turn rows included.

## Acceptance
- **Unit tests:**
  - a multi-turn golden string, with the block before both answers;
  - the first turn's prefix equals `render(user_content)`;
  - each answer follows the one-turn generation prompt for its question;
  - single-turn text is unchanged;
  - the labels are unchanged in kind.
- **Box runs:** recorded in the records below.
  - 0093: the fix check and the centred features;
  - 0094: the retrain and G2;
  - 0095: in distribution.

## NOTES: another reproduction, for a later package (owner, 2026-12-19)
The owner shared another reproduction (`graft_essential.zip`): K2.6 tower, frozen Qwen3-8B, 40.1M-parameter projector, 24,000 COCO captions, 34.5 min on one RTX PRO 6000.
- **Its results** [S, its own logs]:
  - training loss 5.19 → 1.98; held-out loss 2.11 (32 pairs);
  - image-specific captions on 5 unseen Flickr30k photos;
  - **no image-ablation controls and no benchmark,** so by AGENTS.md it shows grounding only qualitatively.
- **How it differs from us,** for single-variable tests later:
  1. **Targets:** one-sentence captions, against our short answers (median 6 characters).
  2. **Format:** hand-built ids with no think block anywhere, the same in training and inference.
  3. **Init:** Baseten's Eq. 4 token-alignment init, folding a least-squares map over the 95,367 shared tokens into Kimi's own projector. It reports relative MSE 0.78 and cosine 0.46, and no loss plateau. Its init file is for a 4,096-wide reader, so ours (2,560) would need its own fit.
  4. **LayerNorm:** LayerNorm(1152) on each merged patch, then concatenated, as Kimi's `PatchMergerMLP` does [V, `src/sightline/vision_k3/modeling_k3_vision.py:760–770`]. Ours is one LayerNorm(4608) over the concatenation (0022).
  5. **Markers:** `<|vision_start|>`/`<|vision_end|>` around the image tokens.
  6. **Preprocessing:** Kimi's aspect-preserving resize (about 280 tokens), against our 448 letterbox.
  7. **Optimiser:** LR 3e-4, weight decay 0, batch 16, cosine decay.
- **Its tower output is taken as ours is:** after `final_layernorm`, then the 2×2 concatenation. That supports reading 0091's pooled-cosine flag as a shared component, not an extraction bug [I].
