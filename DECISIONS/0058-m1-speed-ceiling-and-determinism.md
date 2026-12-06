# DECISION-0058: M1 step-time ceiling, reader freeze, and run-to-run determinism

Date: 2026-12-06
Status: accepted for the freeze; open for the definition of "identical"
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

## Open items
- [U] What "identical" means for speed changes. Owner: project owner. Options:
  (a) deterministic mode, then bitwise identity per change; (b) statistical
  equivalence. Closing step: the owner's choice recorded here.
