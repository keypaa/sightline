"""Code limits (DECISIONS/0059, 0063): at most 500 lines per Python file.

Complexity (McCabe at most 5) is enforced by ruff's C901 in pyproject.toml, with no
exceptions. The vendored Kimi towers are exempt from both.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_LINES = 500
AREAS = ("src", "tools", "modal", "tests")
VENDORED = ("src/sightline/vision_k3/", "src/sightline/vision_k25/")


def line_counts() -> dict[str, int]:
    counts = {}
    for area in AREAS:
        for path in (ROOT / area).rglob("*.py"):
            relative = path.relative_to(ROOT).as_posix()
            if not relative.startswith(VENDORED):
                counts[relative] = len(path.read_text().splitlines())
    return counts


def test_no_file_exceeds_the_line_cap() -> None:
    over = {path: n for path, n in line_counts().items() if n > MAX_LINES}
    assert not over, f"over {MAX_LINES} lines: {over}"
