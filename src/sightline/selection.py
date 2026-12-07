"""Checkpoint selection on a held-out split, with early stopping (DECISIONS/0065).

The periodic exact match in the runner scores training examples, so it cannot show
when held-out accuracy peaks. Selection scores a fixed, answer-balanced subset of
another split every ``eval.every`` steps, keeps the projector with the best mean
exact match over the tasks, and stops after ``eval.patience`` scores in a row
without a new best. Ties keep the earlier step.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import torch

from sightline import g1


def balanced_subset(examples, size: int, seed: int = 0) -> list:
    """``size`` examples split evenly over the tasks, round-robin over each task's answers.

    The M1 splits are ordered by answer, so a plain sample can leave one answer short;
    a round-robin over shuffled answer groups keeps every answer equally represented.
    """

    rng = random.Random(seed)
    by_task: dict[str, dict[str, list]] = {}
    for example in examples:
        by_task.setdefault(example.task, {}).setdefault(example.answer, []).append(example)
    per_task = size // len(by_task)
    chosen = []
    for task in sorted(by_task):
        groups = [rng.sample(group, len(group)) for _, group in sorted(by_task[task].items())]
        interleaved = [e for row in zip_longest(*groups) for e in row if e is not None]
        chosen.extend(interleaved[:per_task])
    return chosen


def mean_score(accuracy: dict[str, float]) -> float:
    return sum(accuracy.values()) / len(accuracy)


@dataclass
class Selector:
    """The best score so far, and whether patience has run out."""

    patience: int
    best_score: float = float("-inf")
    best_step: int | None = None
    since_best: int = 0
    history: list[tuple[int, float]] = field(default_factory=list)

    def update(self, step: int, score: float) -> bool:
        """Record a score; True when it is a new best (strictly greater)."""

        self.history.append((step, score))
        if score > self.best_score:
            self.best_score, self.best_step, self.since_best = score, step, 0
            return True
        self.since_best += 1
        return False

    @property
    def stop(self) -> bool:
        return self.since_best >= self.patience

    def summary(self) -> dict:
        return {
            "selected_step": self.best_step,
            "selected_score": self.best_score,
            "patience_exhausted": self.stop,
            "curve": [{"step": step, "score": score} for step, score in self.history],
        }


def save_projector(projector: torch.nn.Module, step: int, path: Path) -> None:
    """Projector weights and their step, written atomically, in the checkpoint's layout."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"projector": projector.state_dict(), "step": step}, tmp)
    tmp.replace(path)


@dataclass
class Selection:
    """The encoded selection subset, the selector, and where the best projector goes."""

    split: str
    examples: list
    features: torch.Tensor
    prompts: list
    selector: Selector
    path: Path

    @classmethod
    def build(cls, cfg, reader, tower, dataset, device) -> Selection:
        e = cfg.eval
        examples = balanced_subset(getattr(dataset, e.select_split), e.select_size, seed=0)
        features = g1.encode(tower, examples)
        prompts = g1.prompts(reader, examples, features.shape[1], device)
        return cls(
            e.select_split, examples, features, prompts, Selector(e.patience), cfg.best_checkpoint
        )

    def score(self, answerer, projector, step: int) -> dict:
        """Score the subset; a new best is saved before the next step can change it."""

        accuracy = g1.exact_match(answerer, projector, self.examples, self.features, self.prompts)
        score = mean_score(accuracy)
        new_best = self.selector.update(step, score)
        if new_best:
            save_projector(projector, step, self.path)
        return {
            "event": "select",
            "split": self.split,
            "step": step,
            "accuracy": accuracy,
            "score": score,
            "new_best": new_best,
        }
