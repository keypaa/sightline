# AGENTS.md: Sightline

Sightline retrofits vision onto a text-only LLM. A frozen vision tower feeds a small trainable projector, whose output replaces placeholder embeddings in a frozen reader. The goal is a reusable package: choose a reader, a tower and a projector, train, prove the reader *uses* the image, and export a model that sees. The current pairing is the Kimi K3 MoonViT-V2 tower with the Qwen3-1.7B reader. The long-term target is DeepSeek-V4-Flash.

## Where truth lives
- `DECISIONS/`: one dated record per choice. A record overrides every other document. The newest record wins. Never edit an accepted record; supersede it.
- `zenno/memory/findings.md`: dead ends and why they failed. Read it before retrying anything.
- `reports/`: evidence behind each gate (G0, G1, ...).
- `docs/sightline-project-document.md`: the roadmap and the gates.
- When two of these disagree, stop and ask the owner.

## How work is done
1. **Plan first.** Each phase or work package starts with its goal, tests and acceptance criteria, approved by the owner.
2. **Tests first.** Write the test and its frozen pass criterion before the code. Thresholds are recorded before the first run.
3. **Decide in writing.** Any choice not already recorded goes in a new DECISIONS file: a version, dtype, tolerance, threshold, dependency or name. A new unknown is tagged [U], with an owner and a closing step.
4. **Measure, then optimise.** Record a baseline, change one thing, measure again. A speedup must pass the fp32 gate in DECISIONS/0058.
5. **Record every run.** `sightline.record.RunRecord` captures the commit and dirty flag, the resolved config, revisions, the chat-template hash, seeds, library versions, attention backends, dtypes, metrics JSONL and GPU-hours. A result without a run record does not exist.
6. **Git.** One branch per phase. Commit messages say why. No weights, datasets or checkpoints in git. Merge to `main` only with the owner's approval.

## Evidence discipline
Tag every non-trivial claim in notes, comments and DECISIONS:
- **[V]** verified: you read the source or ran the check yourself; cite the file, commit or revision.
- **[S]** secondary: a summary, port or third-party report.
- **[I]** inference.
- **[U]** unknown.

Take numbers from the pinned artifacts (each checkpoint's `config.json`, the tokenizer, run records), never from memory. When two sources conflict, record both.

## Proof of vision (non-negotiable)
Low loss, valid syntax or high exact match on a small set does not show that the reader uses the image.
- Answers are balanced given the question text, so text alone scores at chance.
- Every evaluation reports the image-ablation controls and vision minus blind, with a paired CI. The current G1 controls are blank, mismatched and no-tokens (DECISIONS/0032 and 0055). A negative or null result is reported with the same care as a positive one.

## Fixed design (current values live in DECISIONS)
- **Frozen modules.** The reader and the tower are frozen, in eval mode, in their shipped bf16. A frozen-hash check runs before and after training. Only the projector trains: fp32 parameters, bf16 autocast, fp32 optimizer state.
- **Image marker.** One `<image>` placeholder in the user turn expands to N placeholder positions. N is derived from the tower config, never hard-coded. Projector output replaces their embeddings through `inputs_embeds`.
- **Chat template.** The reader's own, with thinking off. Loss is on the answer tokens plus the end token. A golden-string test pins the rendered prompt.
- **Seeds.** 0, 1 and 2 only.
- **Attention.** SDPA by default. FlashAttention 2 only after a parity test. The backend is recorded in every run record.
- **Current M1 recipe.** `configs/m1_qwen3_k3.json`: LR 3e-5 (0056), speed stack `compile_reader` (0058).

## Code limits
- At most 500 lines per file. McCabe complexity at most 5 (ruff `C901`).
- `tests/unit/test_repo_limits.py` and ruff enforce both, with no exceptions outside the vendored code.
- The vendored Kimi code (`src/sightline/vision_k3/`, `vision_k25/`) is exempt. Keep it byte-for-byte, with the Kimi licence notice.
- No new dependency without a DECISIONS record.

## Commands
- **Environment:** `uv sync` (Python 3.13 locally and on the RTX box, 3.12 in the Modal image; `requires-python >=3.12`; torch 2.13 + cu130).
- **Tests:** `pytest tests/unit/test_<area>.py`. Pick the narrowest file: the full unit suite loads real Qwen3 weights and has used 7 GB+ of RAM. GPU conformance tests run with `pytest -m slow`.
- **Lint:** `ruff check src tests tools modal` and `ruff format --check src tests tools modal`.
- **Modal** (A10G, same code path as local): `python3 modal/run_tool.py [--fetch] -- <tool> [args]`. `<tool>` is any `tools/<tool>.py`, or `pytest`. `--fetch` copies the run's new `experiments/` files back.
- **Train / evaluate / measure:** `PYTHONPATH=src python tools/train.py configs/m1_qwen3_k3.json --mode <mode> [--set key=value ...]`. Modes: `train`, `resume`, `eval`, `probe`, `sweep`, `precision`. A run is one JSON config (`sightline.config`): reader, tower (`k3`, `k26`), projector (`mlp2`), data, training, eval, probe. Change a value with `--set`, e.g. `--set training.seed=1`; never edit code to change a run.
- **Export:** `PYTHONPATH=src python tools/export.py <config> --set training.seed=N --out exports/<name>` writes a model directory; `--check <dir>` must reproduce the run's G1 item by item (DECISIONS/0065). Load it with `sightline.vlm.SightlineVLM.from_pretrained`.
- **G1 report:** `PYTHONPATH=src python tools/g1_report.py` writes `reports/g1.md`. It exits 0 only when G1 passes.
- **Tower extraction:** `tools/extract_k3_vision.py` uses range requests only; never download a full checkpoint. Its `--help` and the manifests in `docs/manifests/` give the pins.

## Hardware
- **Local:** RTX PRO 6000 (sm_120, 96 GB). Check that `torch.cuda.get_arch_list()` includes it before training. FlashAttention 3 and 4 do not run here; FlashAttention 2 needs an sm_120 build. [S]
- **Remote:** Modal A10G (24 GB) for checks, probes and conformance.

## When blocked
Stop. Write down the question and mark what is [U]. Propose two options with their consequences, then let the owner choose.
