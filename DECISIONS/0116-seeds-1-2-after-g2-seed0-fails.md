# 0116: Seeds 1–2 of the two-stage recipe run after G2 seed 0 failed, for the in-distribution claim

- **Date:** 2026-12-22
- **Status:** accepted (owner, 2026-12-22: "Seeds 1–2 first")
- **Work package:** Phase 9, package 5
- **Branch:** `phase9-replicate`
- **Amends 0114's order.** 0114 stopped the package when G2 seed 0 failed (0115). The owner chose to run seeds 1 and 2 anyway, before any re-plan for G2.

## Decision
- **Steps:** 0114's steps 2–4 run unchanged for seeds 1 and 2, with the same code (`c8b4285`) and the same box commands.
- **Gating:**
  - 0114's format-free check criteria, (a) and (b) on 0088's colour items, are the gated claim for seeds 1 and 2, unchanged.
  - **G2 has already failed** (0086: all three seeds must pass), so G2 on seeds 1 and 2 is run and reported, not gated.
- **Reading** (0114's rows for the format-free check):
  - (a) and (b) hold on seeds 1 and 2: 0113 is seed-robust, and two-stage stays the baseline;
  - either fails on seed 1 or 2: 0113 is not seed-robust; re-plan.
- **Reported:** every item in 0114's reported list.
- **After this package:** a G2 re-plan (0115), in plan mode.

## Open items
- **0117:** the seeds 1–2 result.
