# 0062: M1 at the true LR on the RTX PRO 6000: G1 PASS (3/3 seeds); count fails

- **Date:** 2026-12-07
- **Status:** accepted. This restores the G1 sign-off that 0055 suspended.
- **Branch:** `phase3-science`

## Decision
M1 was re-run through the runner with `configs/m1_qwen3_k3.json`, unchanged:
- LR 3e-5 (0056) and `compile_reader` (0058);
- 2,048 steps, global batch 128, micro-batch 8;
- seeds 0, 1 and 2.

The pass rule is the one frozen in 0032 and 0055, implemented in `sightline.evaluate` and `tools/g1_report.py`. Nothing in it changed after the results were seen.

**Evaluation runs the plain reader** (`speed.eager`, commit e45fe78). This rule was set before the G1 numbers were read. A compiled forward recompiles at every KV-cache length during generation. Training still uses `compile_reader`.

## Result (`reports/g1.md`, `experiments/m1/`)

**G1: PASS.** Every seed passes on colour and shape, the 2 tasks the rule needs. `g1_report.py` exits 0. [V]

| Seed | Color | Shape | Count | Count: vision minus best control (bootstrap 95% lower bound) | Count McNemar p |
|---|---|---|---|---|---|
| 0 | 0.869 | 0.807 | 0.016 | +0.016 (+0.006) | 7.8e-3 |
| 1 | 1.000 | 1.000 | 0.558 | +0.456 (+0.412) | 7.8e-66 |
| 2 | 1.000 | 0.996 | 0.032 | −0.012 (−0.036) | 0.42 |

Colour and shape [V]:
- Vision minus the best control is at least +0.75 on every seed, with bootstrap lower bounds of 0.71 or more and McNemar p below 1e-110.
- The untrained projector scores 0 on every task.
- When the blank control lands exactly on chance (0.125 or 0.25), it is one constant answer, and the balanced answers make that score exactly chance.

**Held-out composition (red triangle, 16 test items per task):** [V]

| Seed | Color: held out / others | Shape: held out / others |
|---|---|---|
| 0 | 12/16 / 0.873 | 5/16 / 0.823 |
| 1 | 16/16 / 1.000 | 16/16 / 1.000 |
| 2 | 16/16 / 1.000 | 16/16 / 0.996 |

Seeds 1 and 2 generalise to the unseen pairing. Seed 0 does not for shape: on red triangles it scores 5/16.

## Count: a failure, reported with the same care
Count passes on 1 seed out of 3, and on that seed never for the value 2. Per value on seed 1: 1 → 1.00, 2 → 0.00, 3 → 0.79, 4 → 1.00, 5 → 0.00. The value 5 is outside the training range (train uses 1–4, test 1–5). [V]

**The diagnosis is a template split the reader does not bridge, not a measurement of counting.**
- Train uses only template 0; test uses only template 2 (`SPLIT_TEMPLATES`).
- For count, that means training asked "How many shapes are there?" and test asks "Count the shapes.", a command rather than a question. [V]
- The 22 seed-0 debug generations for count (`--mode eval --set eval.debug_generations=60`, owner run, 2026-12-07) were:
  - 1 bare digit (correct);
  - 9 prose openers ("to count the shapes, we need to");
  - 6 code fences;
  - 6 answers of the form "count 1". [V]
- Training accuracy reached 1.0 on every task by step 200. Training loss was about 1e-7 at the end. [V]
- Most likely the projector also works as a soft prompt for the answer form, tuned to the training wording. Whether that carries over to a new wording varies by seed. [I]

Exact match therefore cannot say whether the projector carries count on seeds 0 and 2. No parser was loosened after these outputs were seen.

## Compute and hardware (RTX PRO 6000, sm_120)
- **GPU-hours:** seed 1 0.836, seed 2 0.871 (about 50 min each, including evaluation). Peak GPU memory 14.0 GB; RSS 7.2 GB. [V]
- **Seed 0 GPU-hours:** not recorded; see NOTES. About 0.85 by analogy. [I]
- **Probe** (`experiments/m1/probe/micro8/`): median step 1.12 s, against 4.78 s on the A10G (0058), so 4.3× faster. Each new sequence length costs one recompile of about 68 s. Peak memory 11.6 GB. [V]
- **Precision gate on this GPU** (`experiments/m1/precision/`):
  - `compile_reader` passes, with gradient relative error 0.142 against bf16's 0.174, and loss relative error 2.0e-3.
  - `fused_rmsnorm` also passes. [V]
- **Code:** seeds 1 and 2 ran at e45fe78. Seed 0 trained at 9dc2568 and was evaluated at e45fe78 [I]. The commit between them changes evaluation only. The records show `dirty: true`, most likely because of untracked run outputs in that checkout. [I]

## Consequences
- The G1 sign-off is restored. M2a may start, under its own entry criteria (project document, section 16).
- The claim is narrowed: the K3 tower plus the projector makes Qwen3-1.7B use the image for **colour and shape**. Count is not shown.

## NOTES (out of scope here; the fix for the next run is a new pre-registered decision)
- **Count rerun design**, two options to choose before the run:
  1. Make the count test template a question, which changes the dataset hash.
  2. Add an answer-format suffix ("Answer with one word.") to every prompt, as LLaVA-style short-answer data does [S]. This changes the golden-string test.

  Either way, select the checkpoint on the val split instead of training a fixed 2,048 steps (about 170 passes over 1,536 examples).
- **[U] Eval mode overwrites the training record.** `RunRecord` writes `run.json` per seed directory, so seed 0's later `--mode eval` run replaced its training record: outcome "G1 evaluation only", 0 GPU-hours. `metrics.jsonl` kept the training events. Owner: project owner. Closing step: write eval-mode records to their own directory, with a test.
- **[U] The blank control is one constant answer.** It hits exactly chance by construction. It is valid under the rule, but weak as a control. Revisit when M2 controls are designed.
