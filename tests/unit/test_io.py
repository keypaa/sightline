from __future__ import annotations

from pathlib import Path

import pytest

from sightline.io import read_jsonl, write_jsonl


def test_round_trip_creates_parents_and_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b.jsonl"
    write_jsonl(path, [{"x": 1}, {"y": [2, 3]}])
    path.write_text(path.read_text() + "\n  \n")
    assert read_jsonl(path) == [{"x": 1}, {"y": [2, 3]}]


def test_missing_file_reads_empty_unless_required(tmp_path: Path) -> None:
    assert read_jsonl(tmp_path / "none.jsonl") == []
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "none.jsonl", missing_ok=False)
