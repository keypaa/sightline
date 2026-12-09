"""Multi-turn rendering (DECISIONS/0071): one row per conversation, loss on assistant turns."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from sightline.config import ReaderConfig
from sightline.objective import IGNORE_INDEX
from sightline.reader import Reader, load_tokenizer

MODEL_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "Qwen3-1.7B"
GOLDEN = Path(__file__).parent / "golden" / "qwen3-1p7b_conversation.txt"
GOLDEN_SHA256 = "b32c7995bd4e7787fd0e9217a1b2eb8875689bd3cd1e83019afdb71b3fb82350"

pytestmark = pytest.mark.skipif(
    not (MODEL_ROOT / "config.json").exists(),
    reason="Qwen3-1.7B snapshot not downloaded; run the WP1 snapshot step",
)

MESSAGES = [
    {"role": "user", "content": "What color is the refrigerator?"},
    {"role": "assistant", "content": "White."},
    {"role": "user", "content": "How many bananas are on top of the fridge?"},
    {"role": "assistant", "content": "Seven."},
]


def reader() -> Reader:
    cfg = ReaderConfig(local_dir=str(MODEL_ROOT))
    return Reader(load_tokenizer(cfg), cfg)


def test_conversation_golden_string() -> None:
    r = reader()
    ids, _ = r.conversation_ids(MESSAGES, 2, "cpu")
    text = r.tok.decode(ids[0])
    assert text == GOLDEN.read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN_SHA256


def test_text_is_the_templates_own_render() -> None:
    r = reader()
    ids, _ = r.conversation_ids(MESSAGES, 3, "cpu")
    first = dict(MESSAGES[0], content=r.cfg.image_token * 3 + MESSAGES[0]["content"])
    expected = r.tok.apply_chat_template(
        [first, *MESSAGES[1:]], tokenize=False, **r.cfg.chat_template_kwargs
    )
    # The template ends with a newline after the last end token; that newline is not
    # part of any turn and is dropped, as M1's rows end on the end token.
    assert r.tok.decode(ids[0]) == expected.removesuffix("\n")


def test_labels_are_the_assistant_turns_and_their_end_tokens_only() -> None:
    r = reader()
    ids, labels = r.conversation_ids(MESSAGES, 2, "cpu")
    assert ids.shape == labels.shape
    supervised = labels[0] != IGNORE_INDEX
    assert torch.equal(labels[0][supervised], ids[0][supervised])
    eos = r.tok.eos_token
    assert r.tok.decode(labels[0][supervised]) == f"White.{eos}Seven.{eos}"
    # Two separate spans: the second user turn sits between them, unsupervised.
    runs = int((supervised[1:] & ~supervised[:-1]).sum()) + int(supervised[0])
    assert runs == 2


def test_placeholders_only_in_the_first_user_turn() -> None:
    r = reader()
    ids, labels = r.conversation_ids(MESSAGES, 5, "cpu")
    positions = (ids[0] == r.placeholder_id).nonzero().flatten()
    assert len(positions) == 5
    assert bool((labels[0][positions] == IGNORE_INDEX).all())
    first_answer = int((labels[0] != IGNORE_INDEX).nonzero()[0])
    assert int(positions.max()) < first_answer


def test_last_turn_matches_what_generation_sees() -> None:
    r = reader()
    ids, labels = r.conversation_ids(MESSAGES, 2, "cpu")
    supervised = (labels[0] != IGNORE_INDEX).nonzero().flatten()
    last_start = int(supervised[-len(r.tok("Seven." + r.tok.eos_token)["input_ids"])])
    first = dict(MESSAGES[0], content=r.cfg.image_token * 2 + MESSAGES[0]["content"])
    prompt = r.tok.apply_chat_template(
        [first, *MESSAGES[1:3]],
        tokenize=False,
        add_generation_prompt=True,
        **r.cfg.chat_template_kwargs,
    )
    assert torch.equal(ids[0][:last_start], r.tok(prompt, return_tensors="pt")["input_ids"][0])


def test_conversation_must_alternate_and_end_on_the_assistant() -> None:
    r = reader()
    with pytest.raises(ValueError):
        r.conversation_ids(MESSAGES[:3], 2, "cpu")
    with pytest.raises(ValueError):
        r.conversation_ids([MESSAGES[1], MESSAGES[0]], 2, "cpu")
