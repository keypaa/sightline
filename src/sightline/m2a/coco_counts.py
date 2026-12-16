"""Count turns taken from COCO instance labels instead of the annotator (DECISIONS/0076).

The annotator miscounted a third of the count claims the verifiers judged (0075), so
count answers come from COCO's own labels. A category is only counted when the
count is unambiguous: 1-3 instances (0079), none crowd-labelled, none smaller than COCO's
"small" class. Every other turn stays as the annotator wrote it.
"""

from __future__ import annotations

import random
from typing import Any

from sightline.m2a.claims import classify_claim

SOURCE = "coco_instances_train2017"
DECISION = "0079"
MAX_COUNT = 3  # DECISIONS/0079: the verifiers and COCO disagree on 4-5
MIN_AREA = 32 * 32  # COCO's "small" object threshold, in pixels

TEMPLATES = (
    "How many {plural} are there?",
    "How many {plural} can you see?",
    "How many {plural} are in the image?",
)

_NUMBER_WORDS = ("One", "Two", "Three", "Four", "Five")

# What one COCO instance is, in the plural. Skis and scissors are labelled as pairs.
PLURALS = {
    "person": "people", "bicycle": "bicycles", "car": "cars", "motorcycle": "motorcycles",
    "airplane": "airplanes", "bus": "buses", "train": "trains", "truck": "trucks",
    "boat": "boats", "traffic light": "traffic lights", "fire hydrant": "fire hydrants",
    "stop sign": "stop signs", "parking meter": "parking meters", "bench": "benches",
    "bird": "birds", "cat": "cats", "dog": "dogs", "horse": "horses", "sheep": "sheep",
    "cow": "cows", "elephant": "elephants", "bear": "bears", "zebra": "zebras",
    "giraffe": "giraffes", "backpack": "backpacks", "umbrella": "umbrellas",
    "handbag": "handbags", "tie": "ties", "suitcase": "suitcases", "frisbee": "frisbees",
    "skis": "pairs of skis", "snowboard": "snowboards", "sports ball": "balls",
    "kite": "kites", "baseball bat": "baseball bats", "baseball glove": "baseball gloves",
    "skateboard": "skateboards", "surfboard": "surfboards", "tennis racket": "tennis rackets",
    "bottle": "bottles", "wine glass": "wine glasses", "cup": "cups", "fork": "forks",
    "knife": "knives", "spoon": "spoons", "bowl": "bowls", "banana": "bananas",
    "apple": "apples", "sandwich": "sandwiches", "orange": "oranges",
    "broccoli": "pieces of broccoli", "carrot": "carrots", "hot dog": "hot dogs",
    "pizza": "pizzas", "donut": "donuts", "cake": "cakes", "chair": "chairs",
    "couch": "couches", "potted plant": "potted plants", "bed": "beds",
    "dining table": "tables", "toilet": "toilets", "tv": "TVs", "laptop": "laptops",
    "mouse": "computer mice", "remote": "remote controls", "keyboard": "keyboards",
    "cell phone": "cell phones", "microwave": "microwaves", "oven": "ovens",
    "toaster": "toasters", "sink": "sinks", "refrigerator": "refrigerators", "book": "books",
    "clock": "clocks", "vase": "vases", "scissors": "pairs of scissors",
    "teddy bear": "teddy bears", "hair drier": "hair dryers", "toothbrush": "toothbrushes",
}  # fmt: skip


def coco_id(file_name: str) -> int:
    """COCO's image id, from its file name (``000000506045.jpg`` -> 506045)."""

    return int(file_name.rsplit(".", 1)[0])


def number_word(n: int) -> str:
    return f"{_NUMBER_WORDS[n - 1]}."


def index_instances(data: dict[str, Any], wanted: set[int]) -> dict[int, list[dict[str, Any]]]:
    """Group the instances of the wanted images, naming each one's category."""

    names = {c["id"]: c["name"] for c in data["categories"]}
    index: dict[int, list[dict[str, Any]]] = {}
    for ann in data["annotations"]:
        if ann["image_id"] in wanted:
            entry = {"category": names[ann["category_id"]], "area": ann["area"]}
            index.setdefault(ann["image_id"], []).append({**entry, "iscrowd": ann["iscrowd"]})
    return index


def eligible_counts(instances: list[dict[str, Any]]) -> dict[str, int]:
    """Categories whose count is unambiguous, with that count."""

    counts: dict[str, int] = {}
    spoiled: set[str] = set()
    for ann in instances:
        counts[ann["category"]] = counts.get(ann["category"], 0) + 1
        if ann["iscrowd"] or ann["area"] < MIN_AREA:
            spoiled.add(ann["category"])
    return {c: n for c, n in sorted(counts.items()) if c not in spoiled and n <= MAX_COUNT}


def _offering(eligible_by_image: dict[int, dict[str, int]]) -> dict[int, list[int]]:
    offering: dict[int, list[int]] = {n: [] for n in range(1, MAX_COUNT + 1)}
    for image in sorted(eligible_by_image):
        for n in set(eligible_by_image[image].values()):
            offering[n].append(image)
    return offering


def _fill(offering: dict[int, list[int]], per_count: int, seed: int) -> dict[int, int] | None:
    """Give each count ``per_count`` images, rarest count first; None if one falls short."""

    rng = random.Random(seed)
    taken: dict[int, int] = {}
    for n in sorted(offering, key=lambda k: (len(offering[k]), -k)):
        free = [image for image in offering[n] if image not in taken]
        if len(free) < per_count:
            return None
        rng.shuffle(free)
        taken.update(dict.fromkeys(free[:per_count], n))
    return taken


def assign_counts(eligible_by_image: dict[int, dict[str, int]], seed: int = 0) -> dict[int, int]:
    """Pick which images get a count turn, and its answer, so every answer 1-3 is equally common.

    Text alone must score at chance on the count question (AGENTS.md), and COCO's
    eligible counts are mostly 1, so the most common answers are capped at the rarest.
    """

    offering = _offering(eligible_by_image)
    per_count = min(len(images) for images in offering.values())
    while per_count > 0:
        taken = _fill(offering, per_count, seed)
        if taken is not None:
            return taken
        per_count -= 1
    return {}


def count_turn(
    image: int, eligible: dict[str, int], n: int | None, seed: int = 0
) -> dict[str, Any] | None:
    """The count question for an image assigned answer ``n``; None when it has no assignment."""

    if n is None:
        return None
    rng = random.Random(f"{seed}:{image}")
    category = rng.choice(sorted(c for c, k in eligible.items() if k == n))
    template = rng.randrange(len(TEMPLATES))
    meta = {"source": SOURCE, "category": category, "n": n, "template": template}
    meta["decision"] = DECISION
    question = TEMPLATES[template].format(plural=PLURALS[category])
    return {"question": question, "answer": number_word(n), "meta": meta}


def has_count_turn(row: dict[str, Any]) -> bool:
    messages = row["messages"]
    return any(_is_count(messages[i : i + 2]) for i in range(0, len(messages) - 1, 2))


def _is_count(pair: list[dict[str, Any]]) -> bool:
    question, answer = (str(m.get("content", "")) for m in pair)
    return classify_claim(question, answer) == "count"


def _swap(pair: list[dict[str, Any]], turn: dict[str, Any]) -> list[dict[str, Any]]:
    question, answer = pair
    return [{**question, "content": turn["question"]}, {**answer, "content": turn["answer"]}]


def replace_count_turns(row: dict[str, Any], turn: dict[str, Any] | None) -> dict[str, Any] | None:
    """Swap the first count turn for ``turn`` and drop the rest; None if no turn is left."""

    messages = row["messages"]
    pairs = [messages[i : i + 2] for i in range(0, len(messages) - 1, 2)]
    counts = [i for i, pair in enumerate(pairs) if _is_count(pair)]
    replaced = {counts[0]: _swap(pairs[counts[0]], turn)} if counts and turn else {}
    kept = [m for i, pair in enumerate(pairs) for m in replaced.get(i, [] if i in counts else pair)]
    if not kept:
        return None
    out = {**row, "messages": kept}
    if replaced:
        out["count_turn"] = turn["meta"]
    return out
