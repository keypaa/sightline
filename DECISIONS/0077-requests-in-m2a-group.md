# 0077: `requests` is declared in the `m2a` dependency group

- **Date:** 2026-12-16
- **Status:** accepted (owner, 2026-12-16: "install requests in the venv")
- **Work package:** M2a (phase 7)
- **Branch:** `phase7-m2a`

## Context
- **Two modules import `requests`** [V]: `src/sightline/m2a/local_transport.py` (the annotator's vLLM transport) and `tools/extract_k3_vision.py` (range requests for the tower).
- **It was never declared** in `pyproject.toml` [V]. It was only present when something else installed it.
- **Two failures followed:**
  - `test_local_transport_rejects_an_empty_completion` failed locally with `ModuleNotFoundError`;
  - the box's first smoke run could not stage images (fixed in 632d50b by switching `build_m2a.py` to `urllib`).
- An earlier note said 0050 covered `requests`. That was wrong: 0050 pins vLLM and transformers only.

## Decision
- Add `requests==2.34.2` to the `m2a` dependency group, next to `pyarrow`, so that `uv sync --group m2a` installs it.
- The lock adds `requests` 2.34.2, `urllib3` 2.8.1 and `charset-normalizer` 3.5.3 [V, `uv.lock`].
- New code keeps using the standard library's `urllib` where it is enough, as `served.py` and `build_m2a.py` do.

## Consequences
- The local unit suite passes without a manual install.
- The box runs a plain `uv sync`, without the group, and doesn't need `requests`: judging goes through `urllib`.

## Open items
None.
