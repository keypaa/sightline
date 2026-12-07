# DECISION-0058: M1 step-time ceiling, reader freeze, and run-to-run determinism

Date: 2026-12-06
Status: accepted
Work package: M1 speed (branch `m1-lr-controls-fix`)

## Freeze the reader in tools/run_m1.py
`run_m1` now calls `freeze_reader(model)` (eval mode, `requires_grad=False`,
parameter hashes). After training it calls `check_frozen` and logs a
`frozen_hash` metric. This closes the DECISIONS/0055 NOTES item.

Modal A10, probe at seed 0, `--lr 3e-5 --micro-batch 8 --probe-steps 20` [V]:

| Build | step_s | peak GPU memory |
|---|---|---|
| 367bcdd, reader not frozen | 8.269 | 18.57 GB |
| reader frozen | 6.396 (repeat 6.393, 6.255) | 12.55 GB |

The unit test `test_frozen_reader_gets_no_grads_and_trains_the_projector_the_same`
shows freezing leaves the losses unchanged on CPU (rel 1e-6). [V] On the GPU,
the before/after losses differ by about as much as two runs of the same build
differ from each other (below). [V]

## Ceiling (FLOPs from config.json, achievable throughput measured)
- Reader: 1.409B non-embedding parameters (28 layers; q/o 2048x2048, k/v
  2048x1024, MLP 3x2048x6144). [V: artifacts/models/Qwen3-1.7B/config.json]
- A step has 128 examples of 275 to 277 tokens, about 35,328 tokens. [V]
- FLOPs per step [I, standard 2NT forward accounting]:
  - Forward: 1.02e14.
  - Backward to the inputs only (frozen): 1.02e14.
  - Projector: 4.9e12.
  - Total frozen: 2.11e14. Total not frozen: 3.10e14.
- Achievable bf16 matmul throughput on the Modal A10, from `tools/bench_matmul.py`
  [V]:
  - 79.4 TFLOPS on a large square matmul.
  - 62 to 73 TFLOPS on the reader's own shapes.
  - 477 GB/s for device-to-device copies.
- Matmul ceiling: about 3.0 s per frozen step at 70 TFLOPS.

## Profile of one frozen step (`--profile-step`) [V]
- GPU kernel time is 6.32 s, so the step is GPU-bound, not host-bound.
- Matmul: 3.30 s, close to the 3.0 s ceiling.
- Other kernels: 2.89 s, mostly fp32 elementwise and reduction kernels and bf16
  casts. That pattern matches the reader's RMSNorm upcast to fp32 and the
  residual adds. [I]
- Flash attention backward: 0.11 s.
- The remaining gap is memory-bound elementwise work. A rough lower bound for it,
  if fused, is 0.3 to 0.7 s. [I] A realistic target is about 3.8 to 4.2 s per
  step on the A10. [I]

## Run-to-run determinism [V]
The same frozen build, run twice on two A10s with seed 0:
- Step 1 losses match bit for bit.
- From step 2 they differ: 0.056 at step 2, 1.6 at step 20.
- The projector hashes differ.

So the pipeline is not bitwise reproducible, even with no change. The likely
source is atomic accumulation in the flash-attention backward
(`flash_bwd_dq_dk_dv_loop_seqk_parallel`). [I] Early training at these losses
amplifies tiny gradient differences.

Consequence: "results identical" cannot be checked bit for bit against this
baseline. The owner chooses the definition (open item below).

## Tools added
- `tools/bench_matmul.py` and `modal/bench_matmul.py`: matmul and copy throughput.
- `run_m1 --probe-steps N` now writes `identity` (exact losses and the
  projector's SHA-256).
- `--profile-step` adds a one-step GPU kernel table.

## Definition of "identical" (owner delegated the choice, 2026-12-06)
Bitwise identity is not checkable, because the baseline itself is not bitwise
reproducible. Deterministic mode would slow the baseline and reject nearly every
remaining speedup. So a speed change is accepted against the baseline's own
noise. The thresholds below were frozen before any candidate was measured.

`run_m1 --grad-check K --candidate <switches>` runs this check. It computes one
step's loss and unclipped projector gradient (`Trainer.loss_and_grad`, the train
step's own code path) K times each for the baseline and the candidate,
interleaved in one process on the same weights and batch. A change passes when
all three hold:
1. **Gradient:** the largest relative L2 difference between a candidate gradient
   and a baseline gradient is at most 2x the baseline's own largest pairwise
   difference (its noise floor). If the floor is exactly 0, the bound is 1e-3.
2. **Loss:** the step loss differs by at most 1e-3 relative.
3. **Speed:** the candidate is at least 3% faster (median over repeats 2 to K).
   The two repeat probes differed by 2.2%.

Each change ships behind a switch in `sightline.speed` and is tested on its own.
The accumulated stack is checked once more by held-out accuracy and controls on
the next full training run. That check is the real end-to-end test; the gate
only screens changes.

## Optimisation log
| # | Change | Gate result | step_s (A10) |
|---|---|---|---|
| 0 | baseline 367bcdd | n/a | 8.269 |
| 1 | freeze reader | CPU test only (before the gate existed) | 6.396 |
| 2 | `fused_rmsnorm` (F.rms_norm) | **fail**: grad 4.1% vs floor 0.94% (bound 1.9%); loss 1.5e-4; 13.4% faster | 5.543 (probe) |
| 2b | `fused_rmsnorm`, autocast off inside | **fail**: grad 4.0% vs floor 0.57%; loss unchanged from 2, so autocast was not the cause | (5.63 in-process) |
| 3 | `compile_reader` (inductor) | **fail**: grad 22.5% vs floor 0.73%; loss 1.9e-3; 22.9% faster | (4.80 in-process) |

All runs are on the Modal A10 at seed 0, `--lr 3e-5 --micro-batch 8`, with 4
interleaved repeats. Outputs are in `experiments/m1_speed/`. [V] The rejected
switches stay in `sightline.speed`, off by default, so they can be re-tested.

Reading [I]: any kernel that rounds bf16 activations differently moves the
step-0 gradient by more than the atomic-accumulation noise. The noise-floor gate
therefore rejects every fusion. Whether a 4 to 22% move matters depends on how
far the bf16 baseline already sits from an fp32 reference, which has not been
measured. [U]

## fp32 reference (owner asked for it, 2026-12-06) [V]
Command: `run_m1 --seed 0 --micro-batch 4 --precision-check 3` on a Modal A10G.
Output is in `experiments/m1_speed/04_precision_check_micro4.txt`.

The reader, the projector inputs and all maths run in fp32 for step 0, then the
weights are restored bit for bit (frozen-hash check passed). The fp32 gradient
repeats exactly (self difference 0.0).

| Variant | loss rel. to fp32 | grad rel. L2 to fp32 (3 repeats) |
|---|---|---|
| bf16 baseline | 1.49e-3 | 0.229, 0.232, 0.232 |
| fused_rmsnorm | 1.34e-3 | 0.218, 0.217, 0.218 |
| compile_reader | 3.19e-3 | 0.232, 0.232, 0.231 |

Reading [I]: the bf16 baseline's step-0 gradient is already about 23% from fp32.
Neither switch moves further from fp32 than bf16 itself. Fused RMSNorm sits
slightly closer, and compile matches on the gradient while doubling the loss
error, which is still under 0.5%. The 4 to 22% moves the noise-floor gate
rejected are smaller than or equal to the error bf16 already accepts. That gate
measured agreement with one rounding pattern, not correctness.

Caveat: this is one batch, at step 0, with a random projector (loss about 19).
The comparison should be repeated at a trained checkpoint before it is relied on.
[U]

### Replacement gate (proposed after seeing these numbers; adopted by the owner 2026-12-07)
Accept a speed switch when, on the fp32 reference:
1. Its worst gradient error is at most 1.10x the bf16 baseline's worst.
2. Its loss error is at most 5e-3 relative.
3. It is at least 3% faster.

The stacked switches are then confirmed end to end by held-out accuracy and
controls on the next full run. Under this rule both `fused_rmsnorm` and
`compile_reader` pass.

**Adopted 2026-12-07** by the owner. Coded as `run_m1.fp32_gate` (1.10x, 5e-3)
and reported per variant by `--precision-check`. Speed comes from
`--probe-steps 20` at micro-batch 8. The noise-floor gate above is retired;
its rejections stand as measurements, not verdicts. Each new switch, and the
stack, goes through this gate before it is used in a run that counts.

## Speed stack under the adopted gate (2026-12-07) [V]
fp32 gate, `--precision-check 3 --candidate compile_reader,fused_rmsnorm` at
micro-batch 4 (`experiments/m1_speed/05_precision_stack.txt`):

| Variant | loss rel. to fp32 | worst grad rel. to fp32 | gate |
|---|---|---|---|
| bf16 baseline | 1.49e-3 | 0.231 | n/a |
| compile_reader | 2.11e-3 | 0.224 | pass |
| fused_rmsnorm | 1.34e-3 | 0.217 | pass |
| both | 2.11e-3 | 0.224 | pass |

Speed, from `--probe-steps 30` at micro-batch 8. The probe now reports median and
max step time (`06_*.txt`):
- Baseline: median 6.276 s per step, peak memory 12.55 GB.
- compile_reader: median 4.780 s per step, 24% faster, peak memory 11.39 GB.
  One timed step took 79.7 s, a recompile for a new sequence length. M1 has
  three lengths, so this is a one-off cost of about 4 min per run. [I]
- compile + fused_rmsnorm: GPU kernel time 4.80 s against 4.73 s for compile
  alone (`05_probe_*.txt`). The fused norm adds nothing once inductor fuses the
  graph.

**Decision: the M1 speed stack is `--speed compile_reader`.** Fused RMSNorm is
dropped because it is redundant under compile. Matmuls now take 4.1 s of the
4.7 s of GPU time per step, against a 3.0 s matmul ceiling. Inductor's matmuls
are slower than eager's 3.3 s. [V] That is the next lead for speed. [U]
