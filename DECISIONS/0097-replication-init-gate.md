# 0097: The token-alignment init reproduces the snapshot's fit: gate 1 passes

- **Date:** 2026-12-19
- **Status:** accepted (result against the gate frozen in 0096)
- **Work package:** Phase 9, package 1
- **Branch:** `phase9-replicate`, commit `ef3bf25`

## Run
- **Command:** `STAGE=init bash replicate.sh` on the RTX PRO 6000 box (`tools/build_alignment_init.py`).
- **Pins:** source `moonshotai/Kimi-K2.6@7eb5002f6aadc958aed6a9177b7ed26bb94011bb`; target `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`.
- **Output:** `hf://buckets/keypa/sightline-runs/replicate/artifacts/init/` holds `init.safetensors` (80,238,568 bytes, SHA-256 `52abb0c9…2b9f`) and `init.json`. **Nothing is on this machine** (owner rule).

## Result [V, the run's output and `init.json`]

| | Ours | Snapshot (`logs/token_alignment_init.json`) | Gate 1 |
|---|---|---|---|
| Shared tokens | 95,367 | 95,367 | = 95,367: pass |
| Relative MSE | 0.7813758 | 0.7813758 | in [0.77, 0.89], ±0.01: pass |
| Mean cosine | 0.4633283 | 0.4633283 | in [0.36, 0.50], ±0.01: pass |

**Gate 1 passes.** The two fits agree to the 7 digits both logs print.

## The file differs from the snapshot's at the bit level
- **Same size and layout:** both files are 80,238,568 bytes, with the same 6 bf16 tensors and offsets [V].
- **Different SHA-256:** the snapshot's `projector_init_token_alignment.safetensors` hashes to `7577e4ff…0f2c` [V].
- **`pre_norm` and `fc1` are bit-identical to Kimi's `mm_projector`** in our pinned tower file [V, `torch.equal` against `artifacts/k26_vision_7eb5002f.safetensors`]. Our builder copies the same bf16 tensors, so the difference is in `fc2`, the fitted layer [I].
- **Likely cause** [I]: the fp32 normal-equation solve on a different GPU gives different low bits, and some bf16 values then round the other way. The identical statistics bound the size of the difference.
- **Not checked [U]:** a tensor-by-tensor comparison of `fc2`. Both files would have to be in one place, and the owner's rule keeps the init off this machine.
  - **Owner:** the owner.
  - **Closing step:** if gate 2 fails, compare `fc2` on the box, or in the bucket via Modal, before anything else.

## Next
- `STAGE=data`, then `smoke`, `train`, `eval` (gate 2, record 0098).
