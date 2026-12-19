# 0098: Our code reproduces the owner's graft: gate 2 passes

- **Date:** 2026-12-19
- **Status:** accepted (result against the gate frozen in 0096)
- **Work package:** Phase 9, package 1
- **Branch:** `phase9-replicate`, commit `5c88fee` (run record: dirty, the known flag issue)

## Runs [V, the box's output and `hf://buckets/keypa/sightline-runs/replicate/`]
- **Init:** gate 1 passed (0097).
- **Train** (`STAGE=train`, seed 0): 1,500 steps at 1.065 s per step, about 27 minutes.
  - Final loss 2.027; mean over the last window 1.872. The snapshot's: 2.016 and 1.907.
  - Gradient norm: mean 0.588, max 0.758.
  - Frozen-reader hash unchanged.
  - **The record of this run** is the first training log (`experiments/logs/train_20261219T163250Z.log`) and the first two lines of `experiments/seed0/metrics.jsonl`. A later resume, started after the owner's PC crashed, found the run already at step 1,500 and trained nothing, but it overwrote `seed0/run.json` with its own empty record. That resume also re-saved `projector.pt` with no steps taken.
- **Eval** (`STAGE=eval`, `tools/image_dependence.py`): 0.036 GPU-hours.

## Gate 2: the 32 held-out pairs (280 visual tokens each)

| Condition | Ours: CE | Ours: − own | Snapshot: CE | Gate |
|---|---|---|---|---|
| own image | 1.946 | — | 2.03 | in [1.8, 2.4]: pass |
| swapped (next image) | 3.452 | +1.505 | 3.40 (+1.37) | ≥ +1.0: pass |
| zeroed visual tokens | 7.269 | +5.322 | 6.97–7.27 | ≥ +3.0: pass |
| no image (empty markers) | 7.013 | +5.066 | 6.97–7.27 | ≥ +3.0: pass |
| text-only | 6.936 | +4.990 | 6.97–7.27 | ≥ +3.0: pass |
| untrained init (reported) | 7.166 | +5.219 | 6.97–7.27 | — |

**All checks hold: gate 2 passes.**
- Every number sits where the snapshot's does. Own and swapped are slightly better than its first run.
- The swap costs +1.5 nats per caption token, so the reader uses which image it sees, not only that an image is present.

## Reported: every val image at 280 tokens, all 5 captions
- **Size:** 79 images, 395 rows.
- **Bootstrap:** paired, clustered by image, 10,000 resamples, seed 0.

| Condition | Mean CE | − own [95 % CI] |
|---|---|---|
| own | 1.893 | — |
| swapped | 3.435 | +1.542 [+1.453, +1.630] |
| zeroed | 7.372 | +5.479 [+5.327, +5.629] |
| no image | 7.022 | +5.129 [+4.986, +5.268] |
| text-only | 6.899 | +5.006 [+4.863, +5.148] |
| untrained init | 7.242 | +5.349 [+5.203, +5.494] |

Every interval is far from 0.

## Demo captions (greedy, 40 tokens, repetition penalty 1.1)
- `flickr_0`: "Two men standing in front of a house."
- `flickr_1`: "A group of men are working on a tower."
- `flickr_2`: "A girl is standing next to a table."
- `flickr_3`: "A man is standing on a ladder outside of a building."
- `flickr_4`: "Two men in a kitchen with pots and pans."
- **Text-only:** the reader opens a think block and says it was given no image.

Every prompt is identical, so the differences between captions come from the image [I]. They match the reference captions in `meta.json` closely: a ladder outside a building, men on a tower structure, two men at a house.

## What this settles
- **The port works.** Vendored tower, Kimi resize, ragged splice, Kimi projector, init, data, schedule and fp32 loss together reproduce a working graft. The failure of 0087 and 0094 lies in what differs between this recipe and M2a, not in the shared modules [I].
- **Bit-level `fc2` [U] (0097) is closed as irrelevant:** gate 2 passes with our own init.

## Next (proposed in 0096, to be planned and approved as package 2)
Move towards our setup **one variable at a time**, each measured with this same eval. The order proposed:
1. Qwen3-4B;
2. letterbox;
3. random init;
4. our Q&A data;
5. the chat template.

The first change that breaks gate 2 is the cause.
