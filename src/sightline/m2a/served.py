"""The judge's caller for a model served by vLLM's OpenAI-compatible server.

The verifiers and the blind reader run on the RTX box, one model at a time
(DECISIONS/0074). This caller has the judge's shape, ``.model`` and
``__call__(image | None, prompt) -> str``, so ``judge_claims`` and
``judge_blind`` use it unchanged. It speaks HTTP with the standard library, so
the project gains no dependency; errors map onto the transport's types, so
the rate-limit breaker and the error rows behave as with the CLI caller.
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from sightline.m2a.images import sniff_image
from sightline.m2a.transport import RateLimited, TransportError

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_SPECIAL = re.compile(r"<\|[a-z0-9_]+\|>")


def extract_answer(raw: str, marker: str | None) -> str:
    """The answer in a reply: after the last `marker` when the model has one.

    A model whose reasoning cannot be turned off (Inkling 2 Mini) is decoded with
    its special tokens kept; a reply with no marker has no answer yet, so it is
    returned empty and becomes an error, never a verdict.
    """

    if not marker:
        return _THINK.sub("", raw or "").strip()
    if marker not in (raw or ""):
        return ""
    return _SPECIAL.sub("", raw.rsplit(marker, 1)[1]).strip()


def _post(url: str, payload: dict[str, Any], timeout: int) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        return error.code, {}
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise TransportError(f"vLLM call failed: {error}") from error


def _image_part(image: Path) -> dict[str, Any]:
    try:
        fmt = sniff_image(Path(image))
        data = Path(image).read_bytes()
    except OSError as error:
        raise TransportError(f"image unreadable: {image}: {error}") from error
    if fmt is None:
        raise TransportError(f"not an image: {image}")
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{fmt.lower()};base64,{b64}"}}


class ServedCaller:
    """One served model, asked one question at a time, at temperature 0."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        chat_template_kwargs: dict[str, Any] | None = None,
        answer_marker: str | None = None,
        max_tokens: int = 512,
        timeout: int = 900,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.chat_template_kwargs = chat_template_kwargs
        self.answer_marker = answer_marker
        self.max_tokens = max_tokens
        self.timeout = timeout

    def payload(self, image: Path | None, prompt: str) -> dict[str, Any]:
        text = {"type": "text", "text": prompt}
        content: Any = prompt if image is None else [_image_part(image), text]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        if self.answer_marker:
            payload["skip_special_tokens"] = False
        return payload

    def __call__(self, image: Path | None, prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        status, body = _post(url, self.payload(image, prompt), self.timeout)
        if status == 429:
            raise RateLimited(status=status, message="vLLM server busy")
        if status != 200:
            raise TransportError(f"vLLM HTTP {status}")
        answer = extract_answer(body["choices"][0]["message"]["content"], self.answer_marker)
        if not answer:
            raise TransportError("vLLM returned no answer")
        return answer
