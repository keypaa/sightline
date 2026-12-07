from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sightline.config import ConfigError, load_config
from sightline.data.batches import load_dataset
from sightline.selection import Selector, balanced_subset, mean_score, save_projector


def test_the_first_best_is_kept_and_patience_stops_the_run() -> None:
    selector = Selector(patience=2)
    scores = [(100, 0.5), (200, 0.8), (300, 0.8), (400, 0.7)]
    new_best = [selector.update(step, score) for step, score in scores]
    assert new_best == [True, True, False, False]
    assert (selector.best_step, selector.best_score) == (200, 0.8)
    assert selector.stop
    assert [p["step"] for p in selector.summary()["curve"]] == [100, 200, 300, 400]


def test_a_new_best_resets_patience() -> None:
    selector = Selector(patience=2)
    for step, score in [(1, 0.5), (2, 0.4), (3, 0.6), (4, 0.6)]:
        selector.update(step, score)
    assert not selector.stop
    assert selector.best_step == 3


def test_the_score_is_the_mean_over_tasks() -> None:
    assert mean_score({"color": 1.0, "shape": 0.5, "count": 0.0}) == 0.5


def example(task: str, answer: str, i: int) -> SimpleNamespace:
    return SimpleNamespace(task=task, answer=answer, i=i)


def test_the_subset_is_even_over_tasks_and_answers() -> None:
    items = [example("color", a, i) for a in ("red", "blue") for i in range(10)]
    items += [example("count", str(n), i) for n in (1, 2, 3, 4) for i in range(10)]
    chosen = balanced_subset(items, 16, seed=0)
    assert len(chosen) == 16
    colors = [e.answer for e in chosen if e.task == "color"]
    counts = [e.answer for e in chosen if e.task == "count"]
    assert sorted(colors) == ["blue"] * 4 + ["red"] * 4
    assert sorted(counts) == ["1", "1", "2", "2", "3", "3", "4", "4"]
    assert balanced_subset(items, 16, seed=0) == chosen


def test_the_m1_val_subset_is_balanced_and_disjoint_from_train() -> None:
    dataset = load_dataset("m1_synthetic", 0)
    chosen = balanced_subset(dataset.val, 240, seed=0)
    assert {e.task for e in chosen} == {"color", "shape", "count"}
    assert all(sum(e.task == t for e in chosen) == 80 for t in ("color", "shape", "count"))
    train_images = {e.image_sha256 for e in dataset.train}
    assert not train_images & {e.image_sha256 for e in chosen}
    assert {e.split for e in chosen} == {"val"}
    assert {e.template_id for e in chosen} == {1}


def test_the_saved_projector_loads_with_its_step(tmp_path) -> None:
    projector = torch.nn.Linear(2, 2)
    save_projector(projector, 300, tmp_path / "best.pt")
    state = torch.load(tmp_path / "best.pt")
    assert state["step"] == 300
    assert torch.equal(state["projector"]["weight"], projector.weight)


def test_selection_is_off_by_default_and_never_on_test() -> None:
    assert load_config(None).eval.select_split is None
    with pytest.raises(ConfigError):
        load_config(None, ["eval.select_split=test", "eval.every=100"])
    with pytest.raises(ConfigError):
        load_config(None, ["eval.select_split=val"])
