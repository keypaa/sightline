# 0080: The capped-count M2a corpus passes the contradiction and planted-error gates

- **Date:** 2026-12-16
- **Status:** accepted (owner, 2026-12-16)
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`

## Context
- **The run:** the 0049 gate on the corpus with count turns capped at three (0079).
  - Sample: 500 real + 500 planted claims, `--sample-seed 1` (0079).
  - Verifiers: Gemma 4 + Inkling 2 Mini (0074).
- **Run record** [V, `hf://buckets/keypa/sightline-runs/m2a_grounding/box_cap3/run.json`]:
  - sightline 33ff4ae, vLLM 0.35.0, transformers 5.27.1;
  - Gemma 4 revision 4d7ae498…, Inkling 2 Mini revision 5703cc20….
- **Two box runs on 2026-12-16:**
  - 20:57–21:04 UTC: one planted claim got an empty answer from Inkling;
  - 21:18–21:21 UTC: a resumed run re-asked only that claim.
- **The first run also wrote into `box/`.** The box's top-level `judge.sh` was its first download, which hard-codes `OUT=box` and runs before the self-update.
  - The run was copied to `box_cap3/`, and `box/` was restored to its 0075 contents again (its earlier rows were unchanged).
  - The top-level script was then replaced with the current one, and the retry wrote to `box_cap3/` directly.
- **Inputs** (0079):
  - `m2a_grounding/cap3/claims.jsonl` 952daa12…
  - `m2a_grounding/cap3/planted.jsonl` 27678eb7…
- **Outputs:**
  - `box_cap3/verdicts.jsonl` b8841f9d…
  - `box_cap3/blind.jsonl` ed6d41e8…
  - Both files also hold rows from the earlier runs, which resumed into them. The gate is computed on the seed-1 sample of the cap-3 claims only.

## Result
Computed with `gate.summarise` and `gate.summarise_planted` on the seed-1 sample [V]. There are 2,000 verdict rows, 0 error rows and `n_unjudged` 0.

| 0049 gate | Result | Threshold | |
|---|---|---|---|
| Real claims contradicted (either verifier) | 50/500 = 0.100; cluster-bootstrap upper 95 = **0.127** (Wilson 0.129) | ≤ 0.15 | **pass** |
| Planted claims rejected | 483/500 = **0.966** | ≥ 0.90 | **pass** |
| Human agreement | not measured | ≥ 0.85 | **open** |
| Blind reproduced | 51/500 = 0.102; count 0/83, text 20/83 | [U] | reported only |

**Real claims by type** (n, Gemma false, Inkling false, either, both):

| Type | n | Gemma | Inkling | Either | Both |
|---|---|---|---|---|---|
| count | 83 | 19 | 11 | 21 | 9 |
| action | 83 | 8 | 4 | 11 | 1 |
| existence | 83 | 5 | 5 | 8 | 2 |
| spatial | 83 | 5 | 2 | 5 | 2 |
| text | 83 | 2 | 1 | 3 | 0 |
| colour | 85 | 2 | 1 | 2 | 1 |

- **Count claims flagged, by answer:** One 4/26, Two 9/27, Three 8/30. Every count answer matches COCO (0079), so these flags are verifier miscounts or COCO labelling errors [I].
- **Planted claims by type** (either verifier rejected): colour 262/266, count 137/150, existence 50/50, spatial 25/25, text 8/8. These are from the first run, before the retry.

## Decision
- **The capped-count corpus passes two of the three 0049 gates:** contradiction and planted rejection.
- **Human agreement (≥ 0.85) is not measured,** so M2a training still waits on it. The owner does not want to label data by hand (0074 NOTES), so how this gate is met is the next decision, in its own record.
- **The corpus for M2a** is `experiments/m2a_iter20k/conversations_cap3.jsonl` and its `split_*_cap3.jsonl` files (0079 hashes), in the bucket under `m2a_iter20k/`.

## Consequences
- **Count is still the weakest type** (21/83 flagged), and the gate passes with counts inside it. The two other gates show no sign of verifier acquiescence (planted rejection 0.966).
- **The contradiction rate is measured on a type-stratified sample.** The corpus is mostly colour turns (19,448 of 30,903), the type with the fewest flags (2/85), so the corpus-weighted rate is lower than 0.100 [I].
- **Text questions are the most answerable without the image** (20/83 blind matches). The blind rate has no threshold yet (0049 [U]).

## Open items
- **[U] Human agreement (0049).** Owner: project owner. Closing step: a record that keeps, shrinks or replaces the floor.
- **[U] Blind-answerability threshold (0049).** Carried over.

## NOTES
- **The Kilo cross-check** (`verdicts_kilo.jsonl`, 359 claims on the original corpus) is still not done. It is informational only.
- **After the gate,** `artifacts/m2a_images` is to be deleted (owner, earlier), and so is `artifacts/coco/`. The gate isn't complete until human agreement is settled.
