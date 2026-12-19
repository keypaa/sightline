"""Multi-turn rendering (DECISIONS/0071, 0092): one row per conversation, loss on answers."""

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
GOLDEN_SHA256 = "ac081ee680b1111054f8a949a56a25eb07541a57439f6de4db7850c16f6207de"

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


def turn_prompts(r: Reader, n_visual: int) -> list[str]:
    """Each user turn rendered as a one-turn generation prompt (DECISIONS/0092)."""

    users = [m["content"] for m in MESSAGES if m["role"] == "user"]
    users[0] = r.cfg.image_token * n_visual + users[0]
    return [r.render(u) for u in users]


def test_every_answer_follows_its_own_generation_prompt() -> None:
    # DECISIONS/0092: each turn is the one-turn generation prompt, its answer and the
    # end token, so every answer (not only the last) is trained as inference prompts it.
    r = reader()
    eos = r.tok.eos_token
    answers = [m["content"] for m in MESSAGES if m["role"] == "assistant"]
    expected = "\n".join(p + a + eos for p, a in zip(turn_prompts(r, 3), answers, strict=True))
    assert r.conversation_text(MESSAGES, 3) == expected
    assert expected.count("<think>\n\n</think>\n\n") == 2


def test_first_turn_prefix_is_the_generation_prompt() -> None:
    r = reader()
    ids, labels = r.conversation_ids(MESSAGES, 3, "cpu")
    first_answer = int((labels[0] != IGNORE_INDEX).nonzero()[0])
    prompt = r.prompt_ids(MESSAGES[0]["content"], 3, "cpu")
    # prompt_ids appends the answer instruction; compare against the bare render.
    bare = r.tok(turn_prompts(r, 3)[0], return_tensors="pt")["input_ids"][0]
    assert torch.equal(ids[0][:first_answer], bare)
    if not r.cfg.answer_instruction:
        assert torch.equal(ids[0][:first_answer], prompt[0])


def test_single_turn_rows_are_unchanged() -> None:
    r = reader()
    single = MESSAGES[:2]
    first = dict(single[0], content=r.cfg.image_token * 3 + single[0]["content"])
    old = r.tok.apply_chat_template(
        [first, single[1]], tokenize=False, **r.cfg.chat_template_kwargs
    )
    assert r.conversation_text(single, 3) == old.removesuffix("\n")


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


def test_each_answer_starts_right_after_its_generation_prompt() -> None:
    r = reader()
    ids, labels = r.conversation_ids(MESSAGES, 2, "cpu")
    supervised = labels[0] != IGNORE_INDEX
    starts = (supervised & ~torch.cat([torch.tensor([False]), supervised[:-1]])).nonzero().flatten()
    for start, prompt in zip(starts.tolist(), turn_prompts(r, 2), strict=True):
        tail = r.tok(prompt, add_special_tokens=False)["input_ids"]
        assert ids[0][start - len(tail) : start].tolist() == tail


def test_conversation_must_alternate_and_end_on_the_assistant() -> None:
    r = reader()
    with pytest.raises(ValueError):
        r.conversation_ids(MESSAGES[:3], 2, "cpu")
    with pytest.raises(ValueError):
        r.conversation_ids([MESSAGES[1], MESSAGES[0]], 2, "cpu")
