# 0064: The second claim verifier is SubQ Savant 1.4, not Particle-1

- **Date:** 2026-12-07
- **Status:** accepted. This supersedes the second model in DECISIONS/0049 item 3. The rest of 0049 stands.
- **Branch:** `phase4-m2a`

## Context
0049 item 3 names two verifiers from families other than the annotator: `opencode/hy4-flash-free` and Particle-1. In the live check for 0063, Particle-1 through opencode's kilo provider was slow and unreliable:
- one call needed two internal retries;
- the next dropped the connection (`ECONNRESET`).

It did answer the planted claim correctly. [V]

## Decision
The owner asked for the new, faster free opencode model (2026-12-07). The second verifier is **`opencode/subq-savant-1.4-free`**, so `VERIFIERS = ("opencode/hy4-flash-free", "opencode/subq-savant-1.4-free")`. Both run through opencode.

## Evidence
Live check, 2026-12-07, on COCO 000000506045 [V]:

| Model | "White (refrigerator)", true | "Red (refrigerator)", planted | Time |
|---|---|---|---|
| opencode/hy4-flash-free | true | false | — |
| opencode/subq-savant-1.4-free | true ("body, interior shelves, and door liners are white") | false ("white, not red") | 2 s / 6 s |
| kilo/particle-ai/particle-1:free | connection dropped | false | slow, with retries |

One image is a smoke test, not a calibration. The planted-error floor (0049 item 9) and the owner's review measure the verifiers properly once the sample is re-judged.

## Consequences
- The judge sample is re-judged with hy4 and SubQ Savant (0063). No earlier verdicts count toward the gate.
- opencode also lists `kilo/subquadratic/subq-savant-1.4`; the free opencode id was chosen. [V, `opencode models`]

## Open items
- **[U] SubQ Savant's model family.** 0049 requires a family other than the annotator's (Qwen3.6); the base model behind SubQ Savant 1.4 is not documented here.
  - Owner: project owner.
  - Closing step: confirm from the provider's model card that it is not a Qwen derivative. If it is, choose another verifier in a new record.
