"""In-distribution items for the 0088 check: count and colour turns of the test split."""

from __future__ import annotations

from pathlib import Path

from sightline.data.conversations import Conversation
from sightline.evaluate import paired_bootstrap
from sightline.m2a import indist


def _conv(cid: int, *turns: tuple[str, str]) -> Conversation:
    messages = []
    for question, answer in turns:
        messages += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    return Conversation(cid, f"sha{cid}", Path(f"img{cid}.jpg"), messages)


CONVS = [
    _conv(1, ("How many dogs are there?", "Two."), ("What color is the dog?", "Brown.")),
    _conv(2, ("What colour is the bus?", "Red."), ("What color is the sign?", "Black and white.")),
    _conv(3, ("how many cars are visible?", "Four."), ("Where is the cat?", "On the sofa.")),
    _conv(
        4,
        ("How many people are there?", "Three."),
    ),
]


def test_count_items_keep_one_to_three_only() -> None:
    items = indist.count_items(CONVS)
    assert [(i.group, i.answer) for i in items] == [(1, 1), (4, 2)]
    assert items[0].choices == ("One.", "Two.", "Three.")
    assert items[0].task == "counts"
    assert items[0].question == "How many dogs are there?"


def test_colour_items_keep_basic_colours_only() -> None:
    items = indist.colour_items(CONVS)
    assert [(i.group, i.choices[i.answer]) for i in items] == [(1, "Brown."), (2, "Red.")]
    assert len(items[0].choices) == 11 and items[0].task == "colours"


def test_item_ids_name_conversation_and_turn() -> None:
    assert [i.id for i in indist.colour_items(CONVS)] == ["1:1", "2:0"]


def test_partners_never_share_a_conversation_and_differ_in_answer() -> None:
    convs = [
        _conv(k, ("What color is it?", c), ("What color is that?", d))
        for k, (c, d) in enumerate([("Red.", "Blue."), ("Blue.", "Red."), ("Green.", "Red.")])
    ]
    items = indist.colour_items(convs)
    partners = indist.partners(items, seed=0)
    for i, j in partners.items():
        assert items[i].group != items[j].group
        assert items[i].answer != items[j].answer


def test_grouped_bootstrap_equals_plain_with_singleton_groups() -> None:
    diffs = [1, 0, 1, 1, -1, 0, 1, 0]
    plain = paired_bootstrap(diffs, n=500, seed=3)
    grouped = paired_bootstrap(diffs, n=500, seed=3, groups=list(range(8)))
    assert grouped["mean"] == plain["mean"]
    assert abs(grouped["lo"] - plain["lo"]) < 0.13 and abs(grouped["hi"] - plain["hi"]) < 0.13


def test_grouped_bootstrap_moves_groups_together() -> None:
    # Two groups whose items all agree: every resample's mean is 1, 0 or 0.5 exactly.
    result = paired_bootstrap([1, 1, 1, 0, 0, 0], n=200, seed=0, groups=[0, 0, 0, 1, 1, 1])
    assert result["mean"] == 0.5
    assert result["lo"] in (0.0, 0.5) and result["hi"] in (0.5, 1.0)
