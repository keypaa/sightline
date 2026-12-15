# 0074: The claim judge runs on the RTX box with Gemma 4 and Inkling 2 Mini served by vLLM

- **Date:** 2026-12-15
- **Status:** accepted (owner, 2026-12-15)
- **Supersedes:** both verifiers of DECISIONS/0073, and the blind model, which follows the first verifier (0053's rule). The rest of 0049, 0052, 0053 and 0063 stands.
- **Branch:** `phase7-m2a`

## Context
- **The free APIs took days.** Through the 0064 opencode pair and then the 0073 Kilo pair, five days of runs judged 359 of the 1,000 sampled claims [V, `verdicts_kilo.jsonl`]. Kilo's free tier stopped each run after about 55 claims.
- **The owner's direction** is to use the RTX PRO 6000 instead, the way the `tell` project does: one script, pulled from the HF bucket, serves each model in turn with vLLM [V, `~/Work/tell/scripts/rtx/generate.sh`].

## Decision
- **Verifiers** (owner's choice):
  ```python
  VERIFIERS = ("google/gemma-4-26B-A4B-it", "thinkingmachines/Inkling-2-Mini")
  ```
  - They come from two families, Google and Thinking Machines. Neither is the annotator's Qwen family (0049 item 3).
  - Qwen4 35B A3B was offered and turned down for that reason.
- **The blind reader is Gemma 4,** the first verifier, under 0053's rule.
- **The route:** `scripts/rtx/judge.sh`, synced to `hf://buckets/keypa/sightline-runs/rtx/`. On the box:
  - it updates itself from the bucket;
  - it checks out `sightline` at `phase7-m2a`, with vLLM in its own venv;
  - it stages the images from COCO, checking each SHA-256;
  - for each model: `vllm serve`, then `verify judge --base-url` with 32 calls in flight, then sync.
- **The judging is unchanged:** the same sample (500 + 500, seed 0, 0052), the same prompt and prompt hash, the same parser.
  - A new caller, `sightline.m2a.served.ServedCaller`, sends the same question over vLLM's OpenAI-compatible API.
  - It uses the standard library's `urllib`, so no dependency is added.
  - `verify report` and the review page read the new verdicts as they are.
- **Settings per model** (`SERVED_SETTINGS` in `judge.py`):
  - Both run at temperature 0, with up to 512 new tokens (Gemma) and `max-model-len` 8,192.
  - **Inkling 2 Mini always reasons; it cannot be turned off** (owner, 2026-12-15). It gets:
    - `reasoning_effort: "none"`, its lowest setting, as tell does;
    - 3,072 new tokens, to leave room for the reasoning;
    - special tokens kept, with the answer read after the last `<|content_text|>`.
  - A reply with no marker becomes an error row and is retried. It is never read as a verdict.
- **Output:** `experiments/m2a_grounding/box/verdicts.jsonl` and `blind.jsonl`, synced to `hf://buckets/keypa/sightline-runs/m2a_grounding/box/`.
  - `run.json` records the sightline commit, the vLLM and transformers versions, and each model's revision.
- **The 359 claims judged by the Kilo pair stay** in `verdicts_kilo.jsonl`. They are compared with the box verdicts claim by claim, as a cross-check that does not count toward the gate.

## Acceptance (fixed before the first run)
- **Smoke,** `SMOKE=1 bash judge.sh`: 5 real and 5 planted claims per model. Every call must return a verdict (true, false or can't-tell) with no error rows.
  - Inkling must answer from the image. If it cannot read images, this record is superseded with another second verifier.
- **Full run:** `n_unjudged` 0 for both models, and 500 blind answers.

## Open items
- **[U] Inkling 2 Mini's image support** under vLLM. Settled by the smoke test.
- **[U] Whether vLLM's release build serves both models.** If not, set `NIGHTLY=1`, as tell needed for Qwen4.

## NOTES
- **The Kilo runs exposed two guard bugs, fixed on 2026-12-10:**
  - with more than one worker, every claim was submitted up front, giving 1,620 rate-limit rows (2430eb1);
  - a late in-flight verdict reset the tripped breaker (dc7f0d4).
- **The owner does not want to label data by hand** (2026-12-15). 0049's human-agreement floor (≥ 0.85) needs a human review. Whether to keep, shrink or replace it is an open question for the owner. It is to be settled in its own record, before the gate is read.
