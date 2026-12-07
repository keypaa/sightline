from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sightline.config import ReaderConfig
from sightline.data.batches import build_batches, load_dataset
from sightline.reader import Reader, load_tokenizer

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
        assert batch.n_supervised == int((batch.labels != -100).sum(dim=1).max())


def test_unknown_dataset_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset("coco", seed=0)
