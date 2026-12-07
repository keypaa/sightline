"""M1 synthetic recognition data.

Tasks: color, shape, count (the G1 tasks). The data is balanced per question
template, with a held-out composition and disjoint template splits. The
generator is deterministic by seed and exposes a hashed manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from sightline.data.synthetic import COLORS, SHAPES

GENERATOR_VERSION = "m1-1"
DEFAULT_SIZE = 448
HELD_OUT = ("red", "triangle")

QUESTION_TEMPLATES = {
    "color": (
        "What color is the shape?",
        "What is the color of the shape?",
        "Which color is the shape?",
    ),
    "shape": (
        "What shape is it?",
        "Which shape is shown?",
        "What is the shape?",
    ),
    "count": (
        "How many shapes are there?",
        "How many shapes do you see?",
        "Count the shapes.",
    ),
}


@dataclass(frozen=True)
class M1Example:
    index: int
    task: str
    question: str
    answer: str
    template_id: int
    split: str
    image: Image.Image
    image_sha256: str
    seed: int
    properties: dict[str, Any]

    def manifest_record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "task": self.task,
            "question": self.question,
            "answer": self.answer,
            "template_id": self.template_id,
            "split": self.split,
            "image_sha256": self.image_sha256,
            "seed": self.seed,
            "properties": self.properties,
        }


@dataclass(frozen=True)
class M1Dataset:
    train: list[M1Example]
    val: list[M1Example]
    test: list[M1Example]
    seed: int


# Object centres as fractions of the canvas, (x_num, x_den, y_num, y_den), by count.
LAYOUTS = {
    1: [(1, 2, 1, 2)],
    2: [(1, 3, 1, 2), (2, 3, 1, 2)],
    3: [(1, 3, 1, 2), (1, 2, 1, 2), (2, 3, 1, 2)],
    4: [(1, 3, 1, 3), (2, 3, 1, 3), (1, 3, 2, 3), (2, 3, 2, 3)],
    5: [(1, 3, 1, 3), (2, 3, 1, 3), (1, 3, 2, 3), (2, 3, 2, 3), (1, 2, 1, 2)],
}


def _positions(count: int, size: int) -> list[tuple[int, int]]:
    if count not in LAYOUTS:
        raise ValueError(count)
    return [(xn * size // xd, yn * size // yd) for xn, xd, yn, yd in LAYOUTS[count]]


def _draw_shape(draw, shape: str, cx: int, cy: int, radius: int, color) -> None:
    if shape == "circle":
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)
    elif shape == "square":
        draw.rectangle([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)
    elif shape == "triangle":
        draw.polygon(
            [(cx, cy - radius), (cx - radius, cy + radius), (cx + radius, cy + radius)],
            fill=color,
        )
    elif shape == "diamond":
        draw.polygon(
            [(cx, cy - radius), (cx + radius, cy), (cx, cy + radius), (cx - radius, cy)],
            fill=color,
        )
    else:
        raise ValueError(shape)


def _draw_tag(draw, tag: int, size: int) -> None:
    """Encode the example index in a 4x4 corner block so images are unique."""

    x0, y0 = size - 8, size - 8
    for bit in range(16):
        color = (0, 0, 0) if (tag >> bit) & 1 else (255, 255, 255)
        draw.point((x0 + bit % 4, y0 + bit // 4), fill=color)


def render_scene(color_rgb, shape: str, count: int, size: int, rng, tag: int) -> Image.Image:
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    positions = _positions(count, size)
    radius = size // 8
    for i in range(count):
        cx, cy = positions[i]
        jx = int(rng.integers(-radius // 4, radius // 4 + 1))
        jy = int(rng.integers(-radius // 4, radius // 4 + 1))
        _draw_shape(draw, shape, cx + jx, cy + jy, radius, color_rgb)
    _draw_tag(draw, tag, size)
    return image


def render_count(count: int, size: int, rng, tag: int) -> Image.Image:
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    positions = _positions(count, size)
    radius = size // 8
    for i in range(count):
        cx, cy = positions[i]
        jx = int(rng.integers(-radius // 4, radius // 4 + 1))
        jy = int(rng.integers(-radius // 4, radius // 4 + 1))
        draw.ellipse(
            [cx + jx - radius, cy + jy - radius, cx + jx + radius, cy + jy + radius],
            fill=(220, 20, 20),
        )
    _draw_tag(draw, tag, size)
    return image


def _image_sha256(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _make_example(
    index: int,
    task: str,
    question: str,
    answer: str,
    template_id: int,
    split: str,
    image: Image.Image,
    seed: int,
    properties: dict[str, Any],
) -> M1Example:
    return M1Example(
        index,
        task,
        question,
        answer,
        template_id,
        split,
        image,
        _image_sha256(image),
        seed,
        properties,
    )


N_PER_COMPOSITION = 16
SPLIT_TEMPLATES = (("train", 0), ("val", 1), ("test", 2))
# Added to train and val to rebalance the answers after holding out one composition.
REBALANCE = {"color": ("red", "circle"), "shape": ("blue", "triangle")}
COUNTS = {"train": ((1, 2, 3, 4), 128), "val": ((1, 2, 3, 4), 128), "test": ((1, 2, 3, 4, 5), 100)}


def _scene_specs(task: str) -> list[tuple[str, int, str, str]]:
    """(split, template, colour, shape) for every single-object scene of a task, in order."""

    compositions = [(color, shape) for color in COLORS for shape in SHAPES]
    per_split = {
        "train": [pair for pair in compositions if pair != HELD_OUT],
        "val": [pair for pair in compositions if pair != HELD_OUT],
        "test": compositions,
    }
    main = [
        (split, template_id, color, shape)
        for split, template_id in SPLIT_TEMPLATES
        for color, shape in per_split[split]
        for _ in range(N_PER_COMPOSITION)
    ]
    extra = [
        (split, template_id, *REBALANCE[task])
        for split, template_id in SPLIT_TEMPLATES[:2]
        for _ in range(N_PER_COMPOSITION)
    ]
    return main + extra


def _count_specs() -> list[tuple[str, int, int]]:
    return [
        (split, template_id, count)
        for split, template_id in SPLIT_TEMPLATES
        for count in COUNTS[split][0]
        for _ in range(COUNTS[split][1])
    ]


def generate_m1_dataset(seed: int = 0, size: int = DEFAULT_SIZE) -> M1Dataset:
    """Colour and shape scenes, then counting scenes, rendered in one seeded stream."""

    rng = np.random.default_rng(seed)
    examples: list[M1Example] = []
    for task in ("color", "shape"):
        for split, template_id, color, shape in _scene_specs(task):
            image = render_scene(COLORS[color], shape, 1, size, rng, len(examples))
            answer = color if task == "color" else shape
            properties = {"color": color, "shape": shape, "count": 1}
            question = QUESTION_TEMPLATES[task][template_id]
            examples.append(
                _make_example(
                    len(examples),
                    task,
                    question,
                    answer,
                    template_id,
                    split,
                    image,
                    seed,
                    properties,
                )
            )
    for split, template_id, count in _count_specs():
        image = render_count(count, size, rng, len(examples))
        question = QUESTION_TEMPLATES["count"][template_id]
        examples.append(
            _make_example(
                len(examples),
                "count",
                question,
                str(count),
                template_id,
                split,
                image,
                seed,
                {"count": count},
            )
        )
    by_split = {split: [e for e in examples if e.split == split] for split, _ in SPLIT_TEMPLATES}
    return M1Dataset(by_split["train"], by_split["val"], by_split["test"], seed)


def manifest_dict(dataset: M1Dataset, seed: int) -> dict[str, Any]:
    return {
        "generator_version": "m1-1",
        "seed": seed,
        "n": len(dataset.train) + len(dataset.val) + len(dataset.test),
        "splits": {
            "train": [e.manifest_record() for e in dataset.train],
            "val": [e.manifest_record() for e in dataset.val],
            "test": [e.manifest_record() for e in dataset.test],
        },
    }


def manifest_hash(dataset: M1Dataset, seed: int) -> str:
    payload = json.dumps(
        manifest_dict(dataset, seed), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()
