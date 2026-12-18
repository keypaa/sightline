"""BLINK items for G2 (DECISIONS/0086): tasks, answer keys, choice rendering, loading."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from sightline.m2a import blink

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def test_the_six_single_image_tasks_and_their_val_sizes() -> None:
    assert blink.SINGLE_IMAGE_TASKS == {
        "Counting": 120,
        "Relative_Depth": 124,
        "Spatial_Relation": 143,
        "Object_Localization": 122,
        "Relative_Reflectance": 134,
        "IQ_Test": 150,
    }


@pytest.mark.parametrize(("answer", "index"), [("(A)", 0), ("(D)", 3), ("C", 2), (" b ", 1)])
def test_answer_index_reads_both_letter_forms(answer: str, index: int) -> None:
    assert blink.answer_index(answer) == index


def test_answer_index_refuses_anything_else() -> None:
    with pytest.raises(ValueError):
        blink.answer_index("(AB)")


@pytest.mark.parametrize(
    ("choice", "rendered"),
    [
        ("3", "Three."),
        ("0", "Zero."),
        ("10", "Ten."),
        ("11", "11."),
        ("yes", "Yes."),
        ("Box A", "Box A."),
        ("A is closer", "A is closer."),
        ("Already.", "Already."),
        ("why?", "Why?"),
    ],
)
def test_render_choice_follows_the_corpus_answer_style(choice: str, rendered: str) -> None:
    assert blink.render_choice(choice) == rendered


def _png() -> dict:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def _write(path, rows) -> None:
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            ("idx", pa.string()),
            ("question", pa.string()),
            ("choices", pa.list_(pa.string())),
            ("answer", pa.string()),
        ]
        + [(f"image_{k}", image) for k in range(1, 5)]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def _row(idx: str, n_images: int = 1) -> dict:
    row = {"idx": idx, "question": "How many cats?", "choices": ["1", "2"], "answer": "(B)"}
    for k in range(1, 5):
        row[f"image_{k}"] = _png() if k <= n_images else None
    return row


def test_load_items_reads_one_task(tmp_path) -> None:
    _write(tmp_path / "Counting" / "val-00000-of-00001.parquet", [_row("val_Counting_1")])
    items = blink.load_items(tmp_path, tasks=("Counting",))
    assert len(items) == 1
    item = items[0]
    assert (item.id, item.task, item.question) == ("val_Counting_1", "Counting", "How many cats?")
    assert item.choices == ("One.", "Two.")
    assert item.answer == 1
    assert item.image().size == (8, 8)


def test_load_items_refuses_a_row_with_two_images(tmp_path) -> None:
    _write(tmp_path / "Counting" / "val-00000-of-00001.parquet", [_row("x", n_images=2)])
    with pytest.raises(ValueError, match="2 images"):
        blink.load_items(tmp_path, tasks=("Counting",))


def test_partners_stay_in_their_task_and_differ_in_answer(tmp_path) -> None:
    rows = [dict(_row(f"c{i}"), answer="(A)" if i % 2 else "(B)") for i in range(6)]
    _write(tmp_path / "Counting" / "val-00000-of-00001.parquet", rows)
    _write(tmp_path / "IQ_Test" / "val-00000-of-00001.parquet", rows[:4])
    items = blink.load_items(tmp_path, tasks=("Counting", "IQ_Test"))
    partners = blink.partners(items, seed=0)
    assert sorted(partners) == list(range(len(items)))
    for i, j in partners.items():
        assert i != j
        assert items[i].task == items[j].task
        assert items[i].answer != items[j].answer
