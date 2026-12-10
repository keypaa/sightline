# 0073: The claim verifiers are Muse Ember 1.1 and Nemotron 3.5 Super VL on Kilo's free tier

- **Date:** 2026-12-10
- **Status:** accepted (owner, 2026-12-10).
- **Supersedes:** both verifiers of DECISIONS/0064, and the blind model of 0053, which follows the first verifier. The rest of 0049, 0052, 0053 and 0063 stands.
- **Branch:** `phase7-m2a`

## Context
- **The 0064 pair hit its free-tier limits.** `opencode/hy4-flash-free` and `opencode/subq-savant-1.4-free` returned HTTP 429 ("Free usage limit reached") on 2026-12-09, then again on 2026-12-10 after about 25 more claims [V].
- At that rate the 957 remaining claims would take more than a month [I].

## Decision
- **The owner proposed Kilo's free Muse Ember 1.1** (2026-12-10). Nemotron 3.5 Super VL is the second verifier:
  ```python
  VERIFIERS = ("kilo/meta/muse-ember-1.1:free", "kilo/nvidia/nemotron-3.5-super-vl:free")
  ```
- **They come from two families,** Meta and NVIDIA, and neither is the annotator's Qwen family (0049 item 3).
- **The blind reader is Muse Ember 1.1.** 0053's rule is that it uses the first verifier's model.
- **A fresh output file:** `experiments/m2a_grounding/verdicts_kilo.jsonl`, with the same sample of 500 real and 500 planted claims, `--sample-seed 0`.
- **No verdict from the 0064 pair counts toward the gate.**
  - The pair left 46 claims judged in `verdicts_2v.jsonl`, which stays untouched.
  - The planted-rejection floor (0049 item 9) must be earned by the new pair.

## Evidence
Live check on 2026-12-10, on COCO 000000151567, with "what animal is in this image, and where exactly is it lying?" [V]:

| Model | Answer |
|---|---|
| kilo/meta/muse-ember-1.1:free | an orange-and-white long-haired cat curled up in the basin of a white sink (correct) |
| kilo/nvidia/nemotron-3.5-super-vl:free | an orange-and-white cat curled up inside a white bathroom sink, head near the faucet (correct) |
| kilo/google/gemma-4-31b-it:free | the call failed |

One image shows that each model sees the image. It is a smoke test, not a calibration.

## Open items
- **[U] The Kilo free tier's rate limits.** If it throttles, the run resumes the same way.
- **[U] Nemotron 3.5 Super VL's base model.** The name says NVIDIA; that it is not a Qwen derivative is unconfirmed.
  - Owner: project owner.
  - Closing step: check its model card, the same check 0064 left open for SubQ Savant.
