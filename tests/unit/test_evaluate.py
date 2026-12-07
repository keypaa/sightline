from __future__ import annotations

import pytest

from sightline.evaluate import (
    EvalExample,
    evaluate_controls,
    exact_match_accuracy,
)

COLORS = ["red", "green", "blue", "yellow", "cyan", "magenta", "orange", "purple"]
EXAMPLES = [EvalExample(index=i, answer=color, image=f"img{i}") for i, color in enumerate(COLORS)]


def answer_image(example, condition):
    return example.answer


def test_exact_match_accuracy() -> None:
    def generate(image, condition):
        return image

    assert exact_match_accuracy(generate, EXAMPLES, answer_image) == 1.0


def test_exact_match_accuracy_partial() -> None:
    def generate(image, condition):
        return "red" if image == "red" else "wrong"

    assert exact_match_accuracy(generate, EXAMPLES, answer_image) == pytest.approx(1 / 8)


def test_controls_collapse_to_chance() -> None:
    def generate(image, condition):
        return image if condition == "real" else "red"

    def image_for(example, condition):
        if condition == "real":
            return example.answer
        return condition

    result = evaluate_controls(generate, EXAMPLES, image_for)
    assert result["real"] == 1.0
    assert result["blank"] == pytest.approx(1 / 8)
    assert result["shuffled"] == pytest.approx(1 / 8)
    assert result["swapped"] == pytest.approx(1 / 8)
    assert result["vision_minus_blind"] == pytest.approx(1 - 1 / 8)
