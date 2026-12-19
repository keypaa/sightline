# 0095: The in-distribution check on m2a_fmt was not run: the box was reclaimed mid-run

- **Date:** 2026-12-19
- **Status:** accepted (owner, 2026-12-19: skip, move to the replication)
- **Work package:** Phase 7 (M2a), closing

## What happened
- `STAGE=indist bash train.sh` on the format-fixed run `m2a_fmt` (0094) stopped part way when the box was reclaimed.
- `tools/g2_blink.py` writes its summary only at the end, so **there is no partial result** [V, the tool's `main`].

## Decision
- **Not rerun now.** The replication of the owner's graft (0096) decides the next step, and this check only describes the run being left behind.
- **The comparison it was meant to give stays open [U]:** 0089 measured counts +0.063 and colours −0.005 on the run before the fix.
  - **Owner:** the owner.
  - **Closing step:** rerun `STAGE=indist bash train.sh` from the checkpoint in `m2a_train/m2a_fmt/`, if the M2a line is ever resumed.
