# 0067: Close two unknowns: the Python version, and SubQ Savant's model family

- **Date:** 2026-12-07
- **Status:** accepted
- **Branch:** `phase6-count`

## Decision

### 1. Python version (closes the [U] in 0066)
- **AGENTS.md was wrong.** The project runs on Python 3.13:
  - the RTX PRO 6000 box ran 3.13.11 (`experiments/m1v/seed0/run.json`) [V];
  - this machine's `uv run python` is 3.13.14 [V].
- **Modal** builds its image with 3.12 (`modal/run_tool.py`).
- `pyproject.toml` allows `>=3.12`, so both are inside the declared range.
- AGENTS.md now states this. Nothing is pinned. Every run record carries its Python version.

### 2. SubQ Savant 1.4 is not a Qwen model (closes the [U] in 0064)
- **Owner statement, 2026-12-07** [S, owner]: SubQ Savant is a newer model from subq.ai, not a Qwen derivative.
- 0049 requires the verifiers to come from a family other than the annotator's (Qwen3.6). With this, the verifier pair in 0064 meets that rule:
  - `opencode/hy4-flash-free`;
  - `opencode/subq-savant-1.4-free`.

## NOTES
- **The count fix** (0062 NOTES) is taken up on this branch, under its own pre-registered record.
