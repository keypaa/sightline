"""Tools start as the box runs them: ``PYTHONPATH=src python tools/<tool>.py`` (0108)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("tool", ["qa_dependence.py", "image_dependence.py", "g2_blink.py"])
def test_tool_imports_with_only_src_on_the_path(tool: str) -> None:
    # PYTHONSAFEPATH drops the script's folder from sys.path, as the box's Python did.
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONSAFEPATH": "1"}
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / tool), "--help"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
