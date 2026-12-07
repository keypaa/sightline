"""Code limits (DECISIONS/0059): at most 500 lines per Python file.

Complexity (McCabe at most 5) is enforced by ruff's C901 in pyproject.toml.
The vendored Kimi towers are exempt. LINE_DEBT holds the files that were over
the cap when it was introduced, at their size then. It may only shrink: a listed
file may not grow, and once it fits under the cap its entry must be deleted.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_LINES = 500
AREAS = ("src", "tools", "modal", "tests")
VENDORED = ("src/sightline/vision_k3/", "src/sightline/vision_k25/")
LINE_DEBT = {
    "src/sightline/m2a/verify.py": 965,
    "tests/unit/test_m2a_verify.py": 649,
    "tests/unit/test_train.py": 526,
    "tools/run_m1.py": 1330,
}


def line_counts() -> dict[str, int]:
    counts = {}
    for area in AREAS:
        for path in (ROOT / area).rglob("*.py"):
            relative = path.relative_to(ROOT).as_posix()
            if not relative.startswith(VENDORED):
                counts[relative] = len(path.read_text().splitlines())
    return counts


def test_no_file_exceeds_the_line_cap() -> None:
    over = {path: n for path, n in line_counts().items() if n > MAX_LINES and path not in LINE_DEBT}
    assert not over, f"over {MAX_LINES} lines: {over}"


def test_line_debt_only_shrinks() -> None:
    counts = line_counts()
    grown = {p: counts[p] for p, cap in LINE_DEBT.items() if counts.get(p, 0) > cap}
    paid = [p for p in LINE_DEBT if counts.get(p, 0) <= MAX_LINES]
    assert not grown, f"debt files grew: {grown}"
    assert not paid, f"now under the cap, delete from LINE_DEBT: {paid}"
