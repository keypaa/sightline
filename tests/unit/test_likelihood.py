"""Likelihood scoring and the G2 report (DECISIONS/0086), with a toy model and no weights."""

from __future__ import annotations

import pytest
import torch

from sightline import likelihood
from sightline.objective import IGNORE_INDEX, answer_only_loss


class ToyLM(torch.nn.Module):
    """A causal-enough toy: logits are a linear map of each position's embedding."""

    def __init__(self, vocab: int = 11, hidden: int = 6) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.head = torch.nn.Linear(hidden, vocab)

    def forward(self, inputs_embeds, **_):
        return type("Out", (), {"logits": self.head(inputs_embeds)})()


def test_choice_score_is_minus_the_training_loss() -> None:
    model = ToyLM()
    prompt = model.embed.weight[torch.tensor([[1, 2, 3]])]
    answer = torch.tensor([[4, 5, 6]])
    score = likelihood.answer_logprob(model, model.embed.weight, prompt, answer)
    ids = torch.cat([torch.tensor([[1, 2, 3]]), answer], dim=1)
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[:, 3:] = answer
    logits = model(inputs_embeds=model.embed.weight[ids]).logits
    loss = answer_only_loss(logits[:, :-1], labels[:, 1:])
    assert score == pytest.approx(-float(loss.detach()), abs=1e-5)


@pytest.mark.parametrize(("scores", "index"), [([0.1, 0.3, 0.2], 1), ([-1.0, -1.0], 0)])
def test_predict_takes_the_best_and_the_lowest_index_on_ties(scores, index) -> None:
    assert likelihood.predict(scores) == index


def _rows(n: int, image: int, controls: dict[str, int]) -> list[dict]:
    """n items: the first ``image`` are right with the image; likewise per control."""

    rows = []
    for i in range(n):
        correct = {"image": i < image} | {c: i < k for c, k in controls.items()}
        rows.append(
            {"id": str(i), "task": "T" if i % 2 else "U", "n_choices": 2, "correct": correct}
        )
    return rows


def test_report_compares_against_the_best_control_and_passes() -> None:
    rows = _rows(200, 150, {"blank": 90, "mismatched": 100, "no_tokens": 80})
    report = likelihood.g2_report(rows)
    assert report["best_control"] == "mismatched"
    assert report["accuracy"]["image"] == pytest.approx(0.75)
    assert report["difference"]["mean"] == pytest.approx(0.25)
    assert report["difference"]["lo"] > 0 and report["g2_pass"]
    assert set(report["per_task"]) == {"T", "U"}
    assert report["chance"] == pytest.approx(0.5)


def test_report_fails_when_a_control_matches_the_image() -> None:
    rows = _rows(200, 100, {"blank": 100, "mismatched": 60, "no_tokens": 60})
    report = likelihood.g2_report(rows)
    assert report["best_control"] == "blank"
    assert not report["g2_pass"]
