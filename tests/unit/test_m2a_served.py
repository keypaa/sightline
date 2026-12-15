"""The judge's caller for a model served by vLLM on the box, with the HTTP call mocked."""

from __future__ import annotations

from pathlib import Path

import pytest

from sightline.m2a.served import ServedCaller, extract_answer
from sightline.m2a.transport import RateLimited, TransportError

URL = "http://localhost:8000/v1"


def _reply(content, status=200):
    body = {"choices": [{"message": {"content": content}}]} if status == 200 else {"error": {}}
    return status, body


@pytest.fixture
def posted(monkeypatch: pytest.MonkeyPatch):
    sent: dict = {}

    def install(reply):
        def fake_post(url, payload, timeout):
            sent.update(url=url, payload=payload)
            return reply

        monkeypatch.setattr("sightline.m2a.served._post", fake_post)
        return sent

    return install


def test_an_image_call_sends_the_image_then_the_prompt(posted, tmp_path: Path) -> None:
    from PIL import Image

    image = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8), "red").save(image)
    sent = posted(_reply("true\nred car"))

    text = ServedCaller("google/gemma-4-26B-A4B-it", base_url=URL)(image, "Is it red?")

    assert text == "true\nred car"
    assert sent["url"] == URL + "/chat/completions"
    content = sent["payload"]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[1] == {"type": "text", "text": "Is it red?"}
    assert sent["payload"]["model"] == "google/gemma-4-26B-A4B-it"
    assert sent["payload"]["temperature"] == 0.0


def test_a_blind_call_sends_text_only(posted) -> None:
    sent = posted(_reply("Red."))

    ServedCaller("m", base_url=URL)(None, "What colour is the car?")

    assert sent["payload"]["messages"][0]["content"] == "What colour is the car?"


def test_a_marker_model_keeps_special_tokens_and_answers_after_the_marker(posted) -> None:
    raw = "<|reasoning|>thinking...<|content_text|>false\nit is blue<|end|>"
    sent = posted(_reply(raw))
    caller = ServedCaller(
        "thinkingmachines/Inkling-2-Mini",
        base_url=URL,
        chat_template_kwargs={"reasoning_effort": "none"},
        answer_marker="<|content_text|>",
    )

    assert caller(None, "p") == "false\nit is blue"
    assert sent["payload"]["skip_special_tokens"] is False
    assert sent["payload"]["chat_template_kwargs"] == {"reasoning_effort": "none"}


def test_extract_answer_drops_a_think_block_without_a_marker() -> None:
    assert extract_answer("<think>hmm</think>\ntrue\nseen", None) == "true\nseen"
    assert extract_answer("no marker here", "<|content_text|>") == ""


def test_429_is_a_rate_limit(posted) -> None:
    posted(_reply(None, status=429))

    with pytest.raises(RateLimited):
        ServedCaller("m", base_url=URL)(None, "p")


def test_an_empty_answer_is_an_error_not_a_verdict(posted) -> None:
    posted(_reply(""))

    with pytest.raises(TransportError):
        ServedCaller("m", base_url=URL)(None, "p")


def test_a_server_error_is_a_transport_error(posted) -> None:
    posted(_reply(None, status=500))

    with pytest.raises(TransportError):
        ServedCaller("m", base_url=URL)(None, "p")


def test_verify_builds_served_callers_with_each_models_settings() -> None:
    import argparse

    from sightline.m2a.verify import _caller

    args = argparse.Namespace(base_url=URL, timeout=60)
    inkling = _caller("thinkingmachines/Inkling-2-Mini", args)
    gemma = _caller("google/gemma-4-26B-A4B-it", args)

    assert isinstance(inkling, ServedCaller) and isinstance(gemma, ServedCaller)
    assert inkling.answer_marker == "<|content_text|>"
    assert inkling.max_tokens > gemma.max_tokens
    assert gemma.answer_marker is None


def test_a_missing_image_is_an_error_row_not_a_crash(tmp_path: Path) -> None:
    with pytest.raises(TransportError):
        ServedCaller("m", base_url=URL)(tmp_path / "gone.jpg", "p")
