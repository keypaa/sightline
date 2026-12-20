# 0106: The image-dependence eval casts tower features to the projector's dtype

- **Date:** 2026-12-20
- **Status:** accepted
- **Work package:** Phase 9, package 2 (ladder rung 6)

## What happened [V, the box's output, ladder r6]
- **Rung 6 trained cleanly:** 1,500 steps on `mlp2`, with `output_scale` calibrated to 0.110016.
- **The eval then crashed before scoring anything:** `RuntimeError: expected scalar type BFloat16 but found Float` in `Projector.norm`.
- **Cause:**
  - the tower emits bf16 features;
  - `KimiProjector` casts its input to its fp32 weights (`src/sightline/projector.py`), but `Projector` (`mlp2`) has no cast;
  - training ran under bf16 autocast (0100, r4), which hid the mismatch;
  - `tools/image_dependence.py` runs without autocast.

## Decision
- **The fix goes in the eval:** `sightline.image_dependence.project(projector, features, dtype)` casts the features to the projector's parameter dtype, then casts the output to the reader's dtype. `Graft.visual` uses it.
- **`Projector` itself is unchanged.** M1's and M2a's training and export paths keep their exact numerics.
- **Rungs 0–5 cannot move:** `KimiProjector` already casts to fp32, so the added cast is a no-op for them.
- **r6's eval runs `mlp2` in fp32 without autocast,** as r4 and r5 ran `kimi_mlp`. Each projector trained under autocast and was scored in fp32.
- **Test:** `test_project_feeds_bf16_tower_features_to_an_fp32_mlp2` failed before the fix and passes after.
