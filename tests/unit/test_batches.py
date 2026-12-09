from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sightline.config import ReaderConfig
from sightline.data.batches import build_batches, load_dataset, merge
from sightline.reader import Reader, load_tokenizer
from sightline.train import Batch

MODEL_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "Qwen3-1.7B"

pytestmark = pytest.mark.skipif(
    not (MODEL_ROOT / "tokenizer.json").exists(), reason="Qwen3-1.7B tokenizer not downloaded"
)


def reference_batch(tok, example, features):
    """The pre-Phase-2 run_m1.build_batches body for one example, kept as the oracle."""

    text = tok.apply_chat_template(
        [{"role": "user", "content": "<|image_pad|>" * features.shape[1] + example.question}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    prompt_ids = tok(text, return_tensors="pt")["input_ids"]
    answer_ids = tok(example.answer + tok.eos_token, add_special_tokens=False, return_tensors="pt")[
        "input_ids"
    ]
    ids = torch.cat([prompt_ids, answer_ids], dim=1)
    labels = torch.full_like(ids, -100)
    labels[:, prompt_ids.shape[1] :] = answer_ids
    return ids, labels


def test_batches_are_identical_to_the_previous_builder() -> None:
    cfg = ReaderConfig(local_dir=str(MODEL_ROOT))
    reader = Reader(load_tokenizer(cfg), cfg)
    examples = load_dataset("m1_synthetic", seed=0).train[:4]
    features = torch.randn(4, 256, 8)
    batches = build_batches(reader, examples, features, "cpu", micro_batch=2)
    assert len(batches) == 2
    for b, batch in enumerate(batches):
        for row in range(2):
            ids, labels = reference_batch(reader.tok, examples[2 * b + row], features[:1])
            assert batch.input_ids[row : row + 1].equal(ids)
            assert batch.labels[row : row + 1].equal(labels)
        assert batch.features.equal(features[2 * b : 2 * b + 2])
        assert batch.n_supervised == int(
            (batch.labels != -100).sum(dim=1).max()
        )  # M1: answer ends the row


def test_unknown_dataset_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset("coco", seed=0)


def _single(ids: list[int], n_answer: int) -> Batch:
    input_ids = torch.tensor([ids])
    labels = torch.full_like(input_ids, -100)
    labels[:, -n_answer:] = input_ids[:, -n_answer:]
    return Batch(input_ids, torch.zeros(1, 1, 4), labels)


def test_equal_lengths_merge_without_a_mask() -> None:
    merged = merge([_single([1, 2, 3], 1), _single([1, 2, 4], 1)], pad_id=0)
    assert merged.attention_mask is None
    assert merged.input_ids.tolist() == [[1, 2, 3], [1, 2, 4]]


def test_mixed_lengths_are_left_padded_so_every_answer_ends_last() -> None:
    """Logit trimming keeps the last positions, so answers must end at the same place."""

    merged = merge([_single([1, 2, 3, 4], 2), _single([1, 2, 5], 1)], pad_id=0)
    assert merged.input_ids.tolist() == [[1, 2, 3, 4], [0, 1, 2, 5]]
    assert merged.attention_mask.tolist() == [[1, 1, 1, 1], [0, 1, 1, 1]]
    assert merged.labels.tolist() == [[-100, -100, 3, 4], [-100, -100, -100, 5]]
    assert merged.n_supervised == 2


def test_g0_dataset_is_32_balanced_colour_scenes_evaluated_on_themselves() -> None:
    from collections import Counter

    dataset = load_dataset("g0_synthetic", seed=0)
    assert len(dataset.train) == 32
    assert dataset.test is dataset.train
    assert {e.task for e in dataset.train} == {"color"}
    assert set(Counter(e.answer for e in dataset.train).values()) == {4}
    assert all(e.question == "What color is the shape?" for e in dataset.train)


def test_merge_counts_the_span_from_the_first_supervised_token() -> None:
    """A multi-turn row supervises mid-row turns too; trimming must keep them."""

    row = Batch(
        torch.tensor([[1, 2, 3, 4, 5, 6]]),
        torch.zeros(1, 1, 4),
        torch.tensor([[-100, 2, -100, -100, 5, 6]]),
    )
    merged = merge([row, _single([1, 2, 3, 4, 7, 8], 1)], pad_id=0)
    assert merged.n_supervised == 5
