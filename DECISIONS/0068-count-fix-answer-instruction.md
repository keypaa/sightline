# 0068: The count fix: one answer-format instruction on every prompt, pre-registered before the run

- **Date:** 2026-12-07
- **Status:** accepted. The rule below was frozen before any m1c run.
- **Branch:** `phase6-count`

## Context
- **The failure.** Count fails G1 on 2 of 3 M1 seeds (0062), and m1v seed 0 scores 0.208, which is chance (0066).
- **Train vs test wording.** Train asks "How many shapes are there?"; test says "Count the shapes.".
- **The reader answers in the wrong form, not with a wrong count** [V, 0062]:
  - prose;
  - code fences;
  - "count 1".
- **Val vs test.** Val count, also asked as a question, reached about 1.0 while test count stayed at chance (0066).
- **Owner decision, 2026-12-07:** add an answer-format suffix (option 2 of the 0062 NOTES). The rejected alternative was to rewrite the test question after seeing it fail. That would have weakened the claim.

## Decision

### 1. The instruction
- **Field:** `ReaderConfig.answer_instruction`.
- **Where it goes:** `Reader.user_content` appends it to every question, after the placeholders and the question. Every path builds its prompt there:
  - training batches;
  - G1, including the no-tokens control;
  - selection;
  - `SightlineVLM.generate`, so the shipped model applies it too.
- **The text,** in `configs/m1c_qwen3_k3.json`: `"\nAnswer with one word or number."`. The newline separator follows LLaVA-1.5's short-answer prompts [S]. The wording is the owner's.
- **Empty means today's prompt, byte for byte.** M1, m1v and G0 are unchanged; a test pins this.
- **Golden string:** `tests/unit/golden/qwen3-1p7b_prompt_instructed.txt`, SHA-256 `005616d7…aa6001`. The original golden string is unchanged.
- **The m1c config** is m1v (0065 selection on val, LR 3e-5, `compile_reader`) with two changes:
  - `run_name: "m1c"`;
  - the instruction.
- **The data is unchanged:** same splits, same templates, same images. The test split still asks count as a command.

### 2. Pass rule (frozen now)
- **Runs:** seeds 0, 1 and 2 of m1c on the RTX PRO 6000. Each seed selects its checkpoint on val as in 0065.
- **Per-task criteria:** unchanged (0032, 0055; `sightline.evaluate.g1_pass`). A task passes when all four hold:
  - vision minus the best control is at least 0.30;
  - McNemar p is below 0.01;
  - the bootstrap lower bound is above 0;
  - every control is within chance.
- **Parser:** exact match after `normalise_answer`. It does not change.
- **The fix works** only if both hold:
  - **count** passes the per-task criteria on **all three seeds**;
  - **colour and shape** still pass on all three seeds.
- **Otherwise the fix has failed.** A colour or shape regression counts as a failure of the fix, and is reported as one.
- **Report:** `tools/g1_report.py --root experiments/m1c --out reports/g1_m1c.md`. `reports/g1.md` (M1) is not overwritten.

### 3. The shipped model
- **If the rule passes:** seed 0 of m1c is exported, chosen by protocol order. It is checked with the 0065 round trip and replaces m1v as the shipped model.
- **If it fails:** m1v stays shipped, and the failure is recorded with the same care.

## Verification before the runs
- **Unit tests:**
  - the instructed golden string;
  - an empty instruction gives the unchanged prompt;
  - the instruction reaches the image prompt and the no-tokens prompt, with the placeholder count unchanged;
  - the shipped configs round-trip.
- `ruff` is clean and `test_repo_limits` passes.
- **Pre-existing, environment only:** `test_text_only_forward_smoke` fails on this machine because the local Qwen3 snapshot has no weight shards. That test is unchanged.
- **Modal probes:** see NOTES.

## NOTES
