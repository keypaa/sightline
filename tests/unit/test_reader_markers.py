"""The replication's prompt layout (DECISIONS/0096): the owner's snapshot, token for token."""

from __future__ import annotations

from pathlib import Path

import pytest

from sightline.config import ReaderConfig
from sightline.reader import Reader, load_tokenizer

MODEL_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "Qwen3-1.7B"
QUESTION = "Describe this image in one sentence."

pytestmark = pytest.mark.skipif(
    not (MODEL_ROOT / "config.json").exists(), reason="Qwen3 tokenizer snapshot not downloaded"
)


def reader() -> Reader:
    cfg = ReaderConfig(local_dir=str(MODEL_ROOT), prompt_format="vision_markers")
    return Reader(load_tokenizer(cfg), cfg)


def test_marker_prompt_golden_string() -> None:
    r = reader()
    text = r.tok.decode(r.prompt_ids(QUESTION, 3, "cpu")[0])
    assert text == (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>"
        "Describe this image in one sentence.<|im_end|>\n<|im_start|>assistant\n"
    )


def test_zero_visual_tokens_keeps_empty_markers_and_none_drops_them() -> None:
    r = reader()
    empty = r.tok.decode(r.marker_prompt(QUESTION, 0))
    assert "<|vision_start|><|vision_end|>Describe" in empty
    text = r.tok.decode(r.marker_prompt(QUESTION, None))
    assert text == (
        "<|im_start|>user\nDescribe this image in one sentence.<|im_end|>\n<|im_start|>assistant\n"
    )


def test_answer_ids_equal_the_snapshots_caption_then_end_token() -> None:
    r = reader()
    caption = "A man standing on a ladder outside of a building."
    snapshot = r._enc(caption) + [r.tok.convert_tokens_to_ids("<|im_end|>")]
    assert r.answer_ids(caption, "cpu")[0].tolist() == snapshot


def test_unknown_prompt_format_is_rejected() -> None:
    with pytest.raises(ValueError):
        ReaderConfig(prompt_format="raw")


# DECISIONS/0100: one prompt entry point for both formats.


def template_reader() -> Reader:
    cfg = ReaderConfig(local_dir=str(MODEL_ROOT), chat_template_kwargs={"enable_thinking": False})
    return Reader(load_tokenizer(cfg), cfg)


def test_prompt_list_marker_path_is_the_marker_prompt() -> None:
    r = reader()
    assert r.prompt_list(QUESTION, 3) == r.marker_prompt(QUESTION, 3)
    assert r.prompt_list(QUESTION, None) == r.marker_prompt(QUESTION, None)


def test_prompt_list_template_path_is_the_rendered_template() -> None:
    r = template_reader()
    text = r.render(r.user_content(QUESTION, 3))
    assert r.prompt_list(QUESTION, 3) == r.tok(text)["input_ids"]
    assert r.prompt_ids(QUESTION, 3, "cpu")[0].tolist() == r.prompt_list(QUESTION, 3)


def test_template_no_image_equals_text_only() -> None:
    r = template_reader()
    assert r.prompt_list(QUESTION, 0) == r.prompt_list(QUESTION, None)
    assert "<think>\n\n</think>" in r.tok.decode(r.prompt_list(QUESTION, None))


def test_template_caption_prompt_lays_out_like_m2as_first_turn() -> None:
    # DECISIONS/0108: m2a_fmt is scored on captions in the layout it trained on.
    r = template_reader()
    turn = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": "A cat."}]
    first = r.conversation_text(turn, 3)
    prompt = r.tok.decode(r.prompt_list(QUESTION, 3))
    assert first.startswith(prompt)
    assert first[len(prompt) :] == "A cat." + r.tok.eos_token
