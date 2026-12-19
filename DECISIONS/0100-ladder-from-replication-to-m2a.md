# 0100: Walk from the working replication to M2a one change at a time, with a frozen "keeps vision" rule

- **Date:** 2026-12-19
- **Status:** accepted (owner, 2026-12-19: plan approved). Frozen before any rung runs.
- **Work package:** Phase 9, package 2
- **Branch:** `phase9-replicate`

## Context
- **The replication works** (0098): own 1.95, swapped +1.51, every removal about +5 nats. **M2a's projector is not used by the reader** (0087, 0094).
- The cause is something that differs between the two recipes [I, 0098].

## Decision: a cumulative ladder (each rung keeps every change above it)

| Rung | Change | Values |
|---|---|---|
| r0 | none: the replication | 0098 |
| r1 | reader → `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c`, with its own token-alignment init (0096's method) | init in `ladder/init_qwen3-4b/` |
| r2 | letterbox 448 | `tower.canvas=448`, `tower.in_patch_limit=null`: 256 tokens per image |
| r3 | the reader's chat template | `prompt_format=template`, `enable_thinking=false`: empty think block, no vision markers |
| r4 | M2a's optimiser (0083, 0084) | LR 1e-4, micro 8 × 4 = 32, warmup 50, weight decay 0.1, cosine to 0 over 1,500 steps, bf16 autocast; loss in fp32 (0099) |
| r5 | random init | `kimi_mlp` without `init_file` |
| r6 | M2a's projector | `mlp2`: LayerNorm(4608), calibrated output scale |

- **Data** (captions → our Q&A) is package 3: it changes what this eval measures.
- **After r6,** data is the only remaining difference from M2a. M2a's feature cache stores the same tower output [I].

## Eval: fixed for every rung
- **Images:** the 79 val images of 0098 (`configs/replicate_eval_rows.json`), × 5 captions = 395 rows. The gate-32 numbers are reported on their first 32.
- **Prompts:** each rung's own prompt format.
  - Under the template, "no image" (no slots) and text-only are the same prompt; both are reported.
  - Under letterbox, all 79 images have 256 tokens, so the swap stays exact.
- **Conditions:** as 0096.

## Frozen rule: a rung keeps vision when, on the 79-image set
- the paired bootstrap is clustered by image, with 10,000 resamples and seed 0;
- **swapped − own** has a lower bound ≥ **+0.5** nats (a third of r0's +1.54);
- **zeroed − own** and **no image − own** each have a lower bound ≥ **+1.0**.

**Reported, not gated:** own CE (it moves with the reader), the gate-32 numbers, demo captions, the training curve.

## Stop rule
- **Stop the ladder at the first rung that fails.**
- **Then run that rung's change alone on r0** (one extra run). This tells the change itself apart from an interaction with an earlier rung.
- **Seed 0 throughout.**

## Gate 1 for other readers
- 0096's gate 1 references only the Kimi → Qwen3-8B fit.
- For another reader (r1's Qwen3-4B), the init's statistics are recorded with no gate.

## Records
- Results go in 0101 onwards, as they come.
