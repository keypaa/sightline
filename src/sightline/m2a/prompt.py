"""The annotator contract: one prompt and one parser.

The prompt hash is the annotator's identity (DECISIONS 0040), so there is exactly
one copy of the prompt; a second copy would make that hash meaningless.
"""

from __future__ import annotations

import json
import re

PROMPT = """Look at the attached image and write a short conversation about it.

Rules:
- 2 or 3 user turns.
- Every user turn asks about one specific, checkable attribute: colour, shape,
  count, or position.
- Every assistant turn must state its answer explicitly in the first few words.
  Do not imply an answer inside a description: write "Red.", not "A red circle."
  when the question asks for the colour.
- When a question asks how many, answer with a number word: "Three."
- Answer only from the image. Do not mention instructions or the task.

Reply with ONLY a JSON object, no prose and no code fence, in exactly this shape:
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}"""


def parse_messages(raw: str) -> list[dict] | None:
    """Extract the JSON object, tolerating code fences and surrounding prose."""

    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    return [m for m in messages if isinstance(m, dict) and "content" in m]
