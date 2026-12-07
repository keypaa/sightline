"""G1 evaluation with the frozen reader: greedy answers under the image controls.

Each example is answered five ways (DECISIONS/0032, 0055):
- correct: its own image;
- blank: a white canvas;
- mismatched: another image of the same task whose answer differs;
- no_tokens: the question alone, with no placeholders;
- untrained: its own image through a freshly initialised projector.

The statistics (chance, paired CIs, the pass rule) live in ``sightline.evaluate``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from PIL import Image

from sightline.backbone import splice
from sightline.evaluate import g1_pass, g1_report, normalise_answer
from sightline.generate import generate_new_tokens
from sightline.reader import Reader

MAX_NEW_TOKENS = 8
TASKS = ("color", "shape", "count")
CONTROLS = ("correct", "blank", "mismatched", "no_tokens", "untrained")


def sample_subset(items: list, n: int | None, seed: int = 0) -> list:
    """Take n items at random, deterministically.

    The M1 splits are ordered by answer, so ``items[:n]`` is a biased sample and a
    fixed stride can alias onto one class. A seeded sample is unbiased and reproducible.
    """

    if n is None or n >= len(items):
        return list(items)
    return random.Random(seed).sample(list(items), n)


def chance_rates(examples) -> dict[str, float]:
    """Guessing rate per task, from the distinct answers the split contains."""

    answers: dict[str, set[str]] = {}
    for example in examples:
        answers.setdefault(example.task, set()).add(example.answer)
    return {task: 1.0 / len(options) for task, options in answers.items()}


def answer_breakdown(examples, indices, correct) -> dict[str, float]:
    """Accuracy split by answer value.

    Train and val use counts 1-4 while test uses 1-5, so only this split tells
    "cannot count" from "has never seen five".
    """

    buckets: dict[str, list[bool]] = {}
    for i, hit in zip(indices, correct, strict=True):
        buckets.setdefault(examples[i].answer, []).append(bool(hit))
    return {answer: round(sum(v) / len(v), 4) for answer, v in sorted(buckets.items())}


def mismatched_partners(examples, indices, seed: int) -> dict[int, int]:
    """Pair each example with the next one, in a seeded order, whose answer differs.

    Picking the first such example in list order gave almost every example the same
    partner (DECISIONS/0055). An example is its own partner only when no other
    answer exists in the task.
    """

    order = list(indices)
    random.Random(seed).shuffle(order)
    partners = {}
    for position, i in enumerate(order):
        rotated = order[position + 1 :] + order[:position]
        partners[i] = next((j for j in rotated if examples[j].answer != examples[i].answer), i)
    return partners


@dataclass
class Answerer:
    """Greedy answers from the frozen reader, with or without visual tokens."""

    reader: Reader
    parser: object = normalise_answer

    def _decode(self, **inputs) -> str:
        generated = generate_new_tokens(
            self.reader.model,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=self.reader.tok.eos_token_id,
            pad_token_id=self.reader.tok.pad_token_id,
            **inputs,
        )
        return self.parser(self.reader.decode(generated[0]))

    def with_image(self, projector, prompt_ids: torch.Tensor, features: torch.Tensor) -> str:
        with torch.no_grad():
            visual = projector(features.float())
            embeds = splice(prompt_ids, visual, self.reader.placeholder_id, self.reader.embedding)
            return self._decode(inputs_embeds=embeds, attention_mask=torch.ones_like(prompt_ids))

    def text_only(self, prompt_ids: torch.Tensor) -> str:
        """New tokens only: decoding the prompt too made this control score 0 (0055)."""

        with torch.no_grad():
            return self._decode(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids))


def tasks_of(examples) -> list[str]:
    """The tasks present, the M1 ones first in their usual order."""

    present = {e.task for e in examples}
    return [t for t in TASKS if t in present] + sorted(present - set(TASKS))


def encode(tower, examples) -> torch.Tensor:
    return torch.cat([tower.encode([e.image]) for e in examples], dim=0)


def prompts(reader: Reader, examples, n_visual: int, device) -> list[torch.Tensor]:
    return [reader.prompt_ids(e.question, n_visual, device) for e in examples]


def exact_match(answerer: Answerer, projector, examples, features, prompt_ids) -> dict:
    """Greedy exact match per task over a fixed subset."""

    hits: dict[str, list[bool]] = {}
    for i, example in enumerate(examples):
        got = answerer.with_image(projector, prompt_ids[i], features[i : i + 1])
        hits.setdefault(example.task, []).append(got == example.answer)
    return {task: round(sum(v) / len(v), 4) for task, v in hits.items()}


def _answers(answerer, projectors, inputs, i: int, partner: int) -> dict[str, str]:
    trained, untrained = projectors
    prompt, text_prompt = inputs["prompts"][i], inputs["text_prompts"][i]
    own, other = inputs["features"][i : i + 1], inputs["features"][partner : partner + 1]
    return {
        "correct": answerer.with_image(trained, prompt, own),
        "blank": answerer.with_image(trained, prompt, inputs["blank"]),
        "mismatched": answerer.with_image(trained, prompt, other),
        "no_tokens": answerer.text_only(text_prompt),
        "untrained": answerer.with_image(untrained, prompt, own),
    }


def _task_results(answerer, projectors, inputs, examples, indices, seed: int) -> dict:
    partners = mismatched_partners(examples, indices, seed)
    results: dict[str, list[bool]] = {control: [] for control in CONTROLS}
    for i in indices:
        answers = _answers(answerer, projectors, inputs, i, partners[i])
        for control, answer in answers.items():
            results[control].append(answer == examples[i].answer)
    return results


def run_g1(answerer: Answerer, tower, projectors, examples, *, canvas: int, seed: int) -> dict:
    """Score every example under every control; ``projectors`` is (trained, untrained)."""

    device = tower.device
    features = encode(tower, examples)
    inputs = {
        "features": features,
        "blank": tower.encode([Image.new("RGB", (canvas, canvas), (255, 255, 255))]),
        "prompts": prompts(answerer.reader, examples, features.shape[1], device),
        "text_prompts": prompts(answerer.reader, examples, 0, device),
    }
    per_task, breakdown = {}, {}
    for task in tasks_of(examples):
        indices = [i for i, e in enumerate(examples) if e.task == task]
        per_task[task] = _task_results(answerer, projectors, inputs, examples, indices, seed)
        breakdown[task] = answer_breakdown(examples, indices, per_task[task]["correct"])
    report = g1_report(per_task, chance_rates(examples))
    return {
        "report": report,
        "g1_pass": g1_pass(report),
        "mismatched_partner_seed": seed,
        "per_task": per_task,
        "answer_breakdown": breakdown,
    }


def debug_generations(answerer: Answerer, tower, projector, examples, n: int) -> list[str]:
    """Expected against generated answers on a seeded sample, to tell decoding from mapping."""

    examples = sample_subset(list(examples), n)
    features = encode(tower, examples)
    ids = prompts(answerer.reader, examples, features.shape[1], tower.device)
    lines = []
    for i, example in enumerate(examples):
        got = answerer.with_image(projector, ids[i], features[i : i + 1])
        lines.append(
            f"[{example.task}] expected={example.answer!r} got={got!r} q={example.question[:70]!r}"
        )
    return lines
