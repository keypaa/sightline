# 0061: G0 re-run at the true LR through the runner: PASS (3/3)

- **Date:** 2026-12-07
- **Status:** accepted. This restores the G0 sign-off that 0055 suspended.
- **Branch:** `phase3-science`

## Decision
G0 is the 32-scene overfit (`sightline.data.synthetic`, 8 colours × 4 shapes, one question). It now runs through the same runner as M1, with `configs/g0_qwen3_k3.json`. That config is the M1 recipe (0056, 0058) with four changes:
- the data (`g0_synthetic`);
- 500 steps;
- all 32 scenes in every step (global batch 32);
- exact match logged every 25 steps.

**LR: 3e-5, the M1 LR** (owner decision, 2026-12-07). The old harness used a base LR of 1e-3, which under the squared-LR bug was an effective 1e-6. No G0-specific LR was tuned.

**Pass rule, frozen before the runs** (project document, G0; `tools/g0_report.py`): every seed reaches 99% exact match within 500 steps, and its blank, mismatched and no-tokens controls stay at or below chance (1/8).

`modal/wp10_overfit.py` is deleted. It duplicated the trainer, used seed 123, and had a hard-coded placeholder id and widths.

## Result (`reports/g0.md`)

| Seed | Steps to 99% | Exact match at step 25 | Correct | Blank | Mismatched | No-tokens | Untrained | McNemar p |
|---|---|---|---|---|---|---|---|---|
| 0 | 50 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 4.7e-10 |
| 1 | 50 | 0.844 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 4.7e-10 |
| 2 | 50 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 4.7e-10 |

**G0: PASS** on all three seeds. [V]
- Records: `experiments/g0/seed{0,1,2}/` (`run.json` and `metrics.jsonl`), copied back with `run_tool --fetch`.
- Compute: Modal A10G, commit a19ac23. Each run took 0.27 GPU-hours, 0.80 in total. The records show `commit: null` because the container has no `.git`; the commit is stated here. [V]

## Supporting changes
- **Left padding.** `sightline.data.batches.merge` pads on the left, and only when answer lengths differ. "magenta" is 3 tokens with the end token; every other colour is 2. Left padding keeps each answer at the end of its row, where the trainer's logit trimming looks; right padding would have silently cut off the shorter answers' targets.
  - M1 batches have equal lengths and are unchanged.
  - Modal probe at seed 0, micro-batch 8, no speed switches (`experiments/phase3/regression_probe.txt`): step-1 loss 21.232345581054688, bit-identical; median 6.273 s against 6.276 s. [V]
- **`modal/run_tool.py --fetch`** copies the files a run wrote under `experiments/` back into the local tree, and never overwrites an existing file.
- **Pillow declared.** `pillow==12.3.0`, the pin the Modal image already used, is added to `pyproject.toml` and `uv.lock`. The runner imports PIL, and a fresh `uv sync` on the RTX PRO 6000 failed without it. This is not a new dependency, only an undeclared one made explicit.

## NOTES
- **G0 is now an easy bar.** The true-LR projector reaches 100% within 50 steps, so G0 checks the plumbing, not learning speed. [I]
- **RTX PRO 6000 probe** (owner, 2026-12-07, M1 config, `compile_reader` on):
  - median step 1.12 s, against 4.78 s on the A10G;
  - peak GPU memory 11.6 GB;
  - one recompile of about 68 s for each new sequence length;
  - step-1 loss 21.2425; a different GPU and compiled kernels, so it is not comparable bit for bit with the A10G.

  It goes in the M1 record (0062). [V]
- **[U] Tower weights could download themselves.** `TowerConfig` could name the public mirror `keypa/MoonViT-V2-K3-f831ab66` at revision a62a3622; it holds the same file (SHA-256 `061ef2cd…858fb`, matching `docs/manifests/`). Owner: project owner. Closing step: decide whether the config should fetch it like the reader.
