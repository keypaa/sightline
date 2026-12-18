"""BLINK's single-image val tasks for the G2 evaluation (DECISIONS/0086).

Each item keeps BLINK's question, its choices rendered in the corpus's answer style
("3" -> "Three.", "yes" -> "Yes."), the gold choice index and the image bytes. The
model trained on one image per conversation, so a row with more images is refused.
Needs pyarrow (``--group m2a``).
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from sightline.g1 import mismatched_partners

SINGLE_IMAGE_TASKS = {
    "Counting": 120,
    "Relative_Depth": 124,
    "Spatial_Relation": 143,
    "Object_Localization": 122,
    "Relative_Reflectance": 134,
    "IQ_Test": 150,
}
"""Task -> number of val items [V, datasets-server, revision a3666eb2]."""

NUMBER_WORDS = "zero one two three four five six seven eight nine ten".split()
IMAGE_COLUMNS = ("image_1", "image_2", "image_3", "image_4")
_LETTER = re.compile(r"^\(?([A-Za-z])\)?$")


@dataclass(frozen=True)
class BlinkItem:
    id: str
    task: str
    question: str
    choices: tuple[str, ...]
    answer: int
    image_bytes: bytes

    def image(self) -> Image.Image:
        with Image.open(io.BytesIO(self.image_bytes)) as image:
            return image.convert("RGB")


def answer_index(answer: str) -> int:
    """The gold choice index from "(D)" or "C"."""

    match = _LETTER.match(answer.strip())
    if match is None:
        raise ValueError(f"not a choice letter: {answer!r}")
    return ord(match.group(1).upper()) - ord("A")


def render_choice(choice: str) -> str:
    """The corpus answer style: number words, a capital, a closing full stop."""

    text = choice.strip()
    if text.isdigit() and int(text) < len(NUMBER_WORDS):
        text = NUMBER_WORDS[int(text)]
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def _item(task: str, row: dict) -> BlinkItem:
    images = [row[c]["bytes"] for c in IMAGE_COLUMNS if row.get(c) and row[c].get("bytes")]
    if len(images) != 1:
        raise ValueError(f"{row['idx']}: {len(images)} images; G2 scores single-image rows only")
    return BlinkItem(
        id=row["idx"],
        task=task,
        question=row["question"],
        choices=tuple(render_choice(c) for c in row["choices"]),
        answer=answer_index(row["answer"]),
        image_bytes=images[0],
    )


def load_items(root: Path, tasks: Iterable[str] = tuple(SINGLE_IMAGE_TASKS)) -> list[BlinkItem]:
    """Every val row of ``tasks`` under ``root/<Task>/val-*.parquet``, in file order."""

    import pyarrow.parquet as pq

    items = []
    for task in tasks:
        for parquet in sorted((Path(root) / task).glob("val-*.parquet")):
            items.extend(_item(task, row) for row in pq.read_table(parquet).to_pylist())
    return items


def partners(items: list[BlinkItem], seed: int) -> dict[int, int]:
    """The mismatched image for each item: same task, different gold index (G1's rule)."""

    pairs: dict[int, int] = {}
    for task in dict.fromkeys(item.task for item in items):
        indices = [i for i, item in enumerate(items) if item.task == task]
        pairs.update(mismatched_partners(items, indices, seed))
    return pairs
