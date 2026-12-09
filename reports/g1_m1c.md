# G1 report: M1b trained projector on held-out M1 data

Generated: 2026-12-09 18:51 UTC

Evaluation split: **test**

Answer parser: **exact**


Thresholds are frozen in `DECISIONS/0032` and implemented in
`sightline.evaluate`: correct minus the best of blank/mismatched/no-tokens
>= 0.30 on at least 2 of 3 tasks, McNemar p < 0.01, bootstrap 95% lower
bound > 0, controls not significantly above chance, and every seed passing.

## Verdict

**G1: PASS**

| seed | verdict | source |
| --- | --- | --- |
| 0 | pass | `experiments/m1c/seed0/metrics.jsonl` |
| 1 | pass | `experiments/m1c/seed1/metrics.jsonl` |
| 2 | pass | `experiments/m1c/seed2/metrics.jsonl` |

## Per task

| seed | task | correct | chance | blank | mismatched | no-tokens | untrained | vision - best control | McNemar p | bootstrap 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | color | 0.984 | 0.125 | 0.125 | 0.002 | 0.125 | 0.000 | +0.859 | 4.60e-126 | +0.826 |
| 0 | shape | 0.982 | 0.250 | 0.250 | 0.000 | 0.000 | 0.000 | +0.732 | 2.60e-113 | +0.693 |
| 0 | count | 0.582 | 0.200 | 0.200 | 0.122 | 0.000 | 0.006 | +0.382 | 6.37e-58 | +0.340 |
| 1 | color | 1.000 | 0.125 | 0.125 | 0.000 | 0.125 | 0.000 | +0.875 | 2.75e-135 | +0.846 |
| 1 | shape | 1.000 | 0.250 | 0.250 | 0.000 | 0.000 | 0.000 | +0.750 | 5.08e-116 | +0.711 |
| 1 | count | 0.618 | 0.200 | 0.200 | 0.100 | 0.000 | 0.000 | +0.418 | 6.41e-26 | +0.346 |
| 2 | color | 1.000 | 0.125 | 0.125 | 0.000 | 0.125 | 0.004 | +0.875 | 2.75e-135 | +0.846 |
| 2 | shape | 0.982 | 0.250 | 0.250 | 0.000 | 0.000 | 0.000 | +0.732 | 2.60e-113 | +0.693 |
| 2 | count | 0.778 | 0.200 | 0.200 | 0.052 | 0.000 | 0.026 | +0.578 | 3.74e-75 | +0.532 |

The untrained-projector column is a diagnostic; it is not one of the
controls the pass criteria minimise over.
