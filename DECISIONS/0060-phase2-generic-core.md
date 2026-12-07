# 0060: Phase 2, the generic core: one config chooses reader, tower and projector

- **Date:** 2026-12-07
- **Status:** accepted (owner approved the Phase 2 plan, 2026-12-07)
- **Branch:** `phase2-core`

## Decision
A run is one JSON file, read by `sightline.config.load_config`. It chooses everything for the run:
- the reader (model id, revision, image token, chat-template kwargs);
- the tower (`k3` or `k26`, weights, attention);
- the projector (`mlp2`, hidden width, output-scale calibration);
- the data (`m1_synthetic`);
- training, evaluation and probe settings.

Two rules hold throughout:
- **The code carries no reader or tower constants.** The placeholder id, hidden size, tower width and visual-token count are read from the tokenizer and the loaded modules, and recorded in `runtime`.
- **The run record is built from the same `Config` object the run used**, so it cannot disagree with what ran (supersedes the hand-built record of 0057).

| Piece | Where |
|---|---|
| Config dataclasses, `load_config`, `--set` overrides | `src/sightline/config.py` |
| Shipped M1 recipe (LR 3e-5 from 0056, `compile_reader` from 0058) | `configs/m1_qwen3_k3.json` |
| Reader: placeholder id, template, prompt and answer ids | `src/sightline/reader.py` |
| Tower registry `{k3, k26}`, `VisionTower`, `load_tower` | `src/sightline/vision.py` |
| Projector registry `{mlp2}`, `build_projector` | `src/sightline/projector.py` |
| Dataset registry and batch builder | `src/sightline/data/batches.py` |
| G1 evaluation and its five controls | `src/sightline/g1.py` |
| fp32 precision check, gate, fingerprint, profiler | `src/sightline/measure.py` |
| Session and modes `train`, `resume`, `eval`, `probe`, `sweep`, `precision` | `src/sightline/runner.py` |
| CLI | `tools/train.py` (48 lines) |

**Command line:**

```bash
python tools/train.py <config.json> --mode <mode> --set key=value ...
```

`--set` may be repeated. The value is parsed as JSON; if it is not valid JSON it is kept as a string. Unknown keys raise an error.

**Outputs:**
- `experiments/<run_name>/seed<seed>/` and `artifacts/<run_name>/seed<seed>/projector.pt`;
- `run_name` defaults to `m1`, and `tools/g1_report.py --root` defaults to `experiments/m1`;
- metric event names are unchanged.

**Deleted:**
- `tools/run_m1.py` (1,330 lines);
- the three encoder wrappers (`vision_encoder.py`, `vision_k3_encoder.py`, `vision_k25_encoder.py`);
- `tests/unit/test_run_m1_{eval,record,visual}.py`, whose tests moved to `test_g1.py`, `test_measure.py` and `test_runner.py`.

**Dropped modes.** The owner chose a clean slate on 2026-12-07; git history keeps all of these:
- the noise-floor `--grad-check`, retired by 0058;
- the `--visual-tokens 1` mean-pool ablation (0036);
- `--debug-logits`, `--filter-answer` and `--parser first-line` (0055 aids).

The record still writes `"parser": "exact"`, so `report_g1` matches its events.

**Record schema 0.2:**
- `seed` replaces `seeds`;
- `models.tower` replaces `models.encoder`;
- the attention backends come from the loaded modules.

## Evidence
- **Dataset.** `manifest_hash(generate_m1_dataset(0), 0)` is `a20be597…f57b` before and after the generator refactor (`experiments/phase2/manifest_hash_seed0.txt`). [V]
- **Batches.** `test_batches.py` compares the new builder against the old `build_batches` body, kept in the test as the oracle. `input_ids`, labels and features are equal. [V]
- **Eval parity** (Modal A10G, checkpoint `artifacts/m1b/seed0`, 30 test examples, no speed switches).
  - Before, from `main` via `run_m1 --eval-only`: `experiments/phase2/eval_baseline.txt`.
  - After: `train --mode eval --set run_name=m1b --set eval.limit=30`, in `eval_parity.txt`.
  - The G1 report (accuracies, controls, McNemar, bootstrap, untrained) and the per-answer breakdown are identical. [V]
  - Values: color 8/8, shape 12/13 (one diamond wrong), count 0/9, every control 0.
- **No-regression probe:** see "Regression probe" below.
- **Lines** (non-vendored Python, `main` 844d6c8 → this branch): [V]

  | Area | Before | After |
  |---|---:|---:|
  | src | 4,787 | 5,552 |
  | tools | 3,164 | 1,882 |
  | modal | 397 | 394 |
  | tests | 7,044 | 7,198 |
  | **Total** | **15,392** | **15,026** (−366) |

  `src` grew because the training logic moved out of `tools/` into tested modules.
- **Limits.**
  - Training-path debt paid: `run_m1.py`, `config.py`, `backbone.py`, `report_g1.py`, `data/m1_synthetic.py` and `test_train.py` are off both debt lists.
  - What remains is M2a (Phase 4), plus `modal/wp10_overfit.py` (Phase 3). [V]

## Regression probe
Command, run on a Modal A10G from commit bd3b00f:

```bash
python3 modal/run_tool.py -- train configs/m1_qwen3_k3.json --mode probe --set probe.steps=20 --set 'training.speed=[]'
```

Output: `experiments/phase2/regression_probe.txt`.
- **Step-1 loss:** 21.232345581054688, bit-identical to the pre-refactor value. [V]
- **Median step time:** 6.332 s against 6.276 s, +0.9%, within the 3% bound. [V]
- **Peak GPU memory:** 12,552 MB, unchanged. [V]

## NOTES
- `make_attention_mask` and `make_position_ids` stay. The plan listed them as test-only, but the fp32 conformance test of padded batches uses them. [V]
- `src/sightline/data/batches.py` is where the plan's `data.py` lives: `sightline/data/` is already a package.
- The untrained-projector control is the next projector drawn from the seeded stream, as before. In `eval` mode that is the draw right after the trained projector's initialisation. [V]
- [U] `.venv/` in the repo root is a partial environment created by a stray `uv run` on 2026-12-07. It is git-ignored. Owner: project owner, to delete or keep.
