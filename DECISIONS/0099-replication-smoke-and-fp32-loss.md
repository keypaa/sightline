# 0099: The replication smoke runs; the training loss is now computed in fp32, as the snapshot's

- **Date:** 2026-12-19
- **Status:** accepted
- **Work package:** Phase 9, package 1
- **Branch:** `phase9-replicate`. The smoke ran at commit `ef3bf25`; the fix lands after it.

## Data stage [V, the box's output]
- `lmms-lab/COCO-Caption@c3213b54…` val: 13 shards, **40,504 rows**, matching the dataset card.
- `lmms-lab/flickr30k@765d117f…`: 5 demo images.

## Smoke (`STAGE=smoke`: 2 warm-up and 20 timed steps on 8 training images, seed 0) [V]
- **The online path works:** the live tower, per-image token counts, the Kimi projector from the init, and the hand-built prompt.
- **Speed:** step 1.11 s (median 1.108, max 1.122), so 1,500 steps take about 28 minutes. Peak GPU memory 47.2 GB, RSS 6.4 GB.
- **Loss:** 6.75 at the first step, 2.22 at the 22nd, on 40 pairs seen over and over. Projector SHA-256 `08b56168…ca38`.

## Found: the loss was computed in bf16
- **Evidence:** every logged loss is a bf16 value (6.15625, 2.21875, 3.078125) [V].
- **Cause:** `objective.answer_only_loss` ran `F.cross_entropy` in the logits' dtype [V, `src/sightline/objective.py`].
  - **M1 and M2a were not affected** [I]: they ran under bf16 autocast, which runs `cross_entropy` in fp32.
  - **The replication turns autocast off** (0096), so the reader's bf16 logits went straight into a bf16 loss and its gradient.
- **The snapshot's trainer** passes `labels=` to the HF model, whose loss casts the logits to fp32 [S, transformers' `ForCausalLMLoss`].

## Decision
- **`answer_only_loss` casts the logits to fp32,** whatever their dtype.
  - **Test, written first and seen failing:** bf16 logits give an fp32 loss equal to the fp32 computation.
  - **Under autocast** the result is unchanged [I], since autocast already ran the loss in fp32.
- **Next:** `STAGE=train`, then `eval` (gate 2, record 0098).
