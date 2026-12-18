"""In-distribution items for the check after G2's failure (DECISIONS/0088).

Count and colour turns of the cap-3 test split become multiple-choice items with the
same shape as BLINK's, so the G2 scoring path runs on them unchanged. Each turn is
scored as a single-turn prompt; ``group`` is its conversation, for the bootstrap and
for the mismatched image, which never comes from the same conversation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image

from sightline.data.conversations import Conversation

COUNTS = ("One.", "Two.", "Three.")
COLOURS = tuple(
    f"{c}." for c in "Red Blue White Black Green Yellow Brown Orange Pink Gray Purple".split()
)
SETS = {
    "counts": (("how many",), COUNTS),
    "colours": (("what color", "what colour"), COLOURS),
}


@dataclass(frozen=True)
class TurnItem:
    id: str
    task: str
    question: str
    choices: tuple[str, ...]
    answer: int
    group: int
    conversation: Conversation

    def image(self) -> Image.Image:
        return self.conversation.image()


def _items(conversations: list[Conversation], task: str) -> list[TurnItem]:
    prefixes, choices = SETS[task]
    items = []
    for conv in conversations:
        turns = zip(conv.messages[::2], conv.messages[1::2], strict=True)
        for k, (user, assistant) in enumerate(turns):
            question, answer = user["content"], assistant["content"].strip()
            if question.lower().startswith(prefixes) and answer in choices:
                items.append(
                    TurnItem(
                        f"{conv.id}:{k}",
                        task,
                        question,
                        choices,
                        choices.index(answer),
                        conv.id,
                        conv,
                    )
                )
    return items


def count_items(conversations: list[Conversation]) -> list[TurnItem]:
    return _items(conversations, "counts")


def colour_items(conversations: list[Conversation]) -> list[TurnItem]:
    return _items(conversations, "colours")


def partners(items: list[TurnItem], seed: int) -> dict[int, int]:
    """Per set, the next item in a seeded order from another conversation, answer differing."""

    pairs: dict[int, int] = {}
    for task in dict.fromkeys(item.task for item in items):
        order = [i for i, item in enumerate(items) if item.task == task]
        random.Random(seed).shuffle(order)
        for position, i in enumerate(order):
            rotated = order[position + 1 :] + order[:position]
            pairs[i] = next(j for j in rotated if _fits(items[i], items[j]))
    return pairs


def _fits(item: TurnItem, other: TurnItem) -> bool:
    return other.group != item.group and other.answer != item.answer
