"""Count turns taken from COCO instance labels (DECISIONS/0076). Criteria frozen before the code."""

from __future__ import annotations

from sightline.m2a.claims import classify_claim
from sightline.m2a.coco_counts import (
    PLURALS,
    TEMPLATES,
    assign_counts,
    coco_id,
    count_turn,
    eligible_counts,
    has_count_turn,
    index_instances,
    number_word,
    replace_count_turns,
)

BIG = 40 * 40


def _ann(category, area=BIG, crowd=0):
    return {"category": category, "area": area, "iscrowd": crowd}


def _row(*pairs):
    messages = []
    for question, answer in pairs:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer})
    return {"file_name": "000000506045.jpg", "messages": messages}


def test_eligible_counts_keeps_one_to_three_large_uncrowded_instances():
    # DECISIONS/0079: four or more instances are not counted.
    anns = [_ann("dog")] * 2 + [_ann("cat")] * 3 + [_ann("car")] * 4
    assert eligible_counts(anns) == {"dog": 2, "cat": 3}


def test_a_crowd_or_small_instance_makes_the_category_ineligible():
    anns = [_ann("person"), _ann("person", crowd=1), _ann("bird"), _ann("bird", area=31 * 31)]
    anns += [_ann("cup", area=32 * 32)]
    assert eligible_counts(anns) == {"cup": 1}


def test_plural_table_covers_the_80_coco_categories():
    assert len(PLURALS) == 80
    assert PLURALS["person"] == "people"
    # One COCO "skis" instance is a pair, so the question has to count pairs.
    assert PLURALS["skis"] == "pairs of skis"


def test_coco_id_comes_from_the_file_name():
    assert coco_id("000000506045.jpg") == 506045


def test_number_words_are_capitalised_sentences():
    assert [number_word(n) for n in (1, 2, 3)] == ["One.", "Two.", "Three."]


def test_count_turn_is_deterministic_and_reads_as_a_count():
    eligible = {"dog": 2, "cat": 2, "person": 1}
    first = count_turn(506045, eligible, 2, seed=0)
    assert first == count_turn(506045, eligible, 2, seed=0)
    question, answer, meta = first["question"], first["answer"], first["meta"]
    assert meta["category"] in ("dog", "cat") and meta["n"] == 2
    assert question == TEMPLATES[meta["template"]].format(plural=PLURALS[meta["category"]])
    assert answer == "Two."
    assert meta["source"] == "coco_instances_train2017" and meta["decision"] == "0079"
    assert classify_claim(question, answer) == "count"


def test_count_turn_is_none_without_an_assignment():
    assert count_turn(1, {"dog": 2}, None, seed=0) is None


def test_assign_counts_balances_the_answers():
    # 1 is offered by every image, 3 by only two: each answer gets two images.
    eligible = {i: {"person": 1} for i in range(20)}
    for i in range(6):
        eligible[i]["dog"] = 2
    eligible[0]["cat"] = 3
    eligible[1]["cat"] = 3
    picked = assign_counts(eligible, seed=0)
    per_answer = {n: sum(1 for v in picked.values() if v == n) for n in range(1, 4)}
    assert per_answer == {n: 2 for n in range(1, 4)}
    assert all(n in eligible[image].values() for image, n in picked.items())
    assert picked == assign_counts(eligible, seed=0)


def test_assign_counts_is_empty_when_an_answer_is_never_offered():
    assert assign_counts({1: {"dog": 1}, 2: {"cat": 2}}, seed=0) == {}


def test_has_count_turn():
    assert has_count_turn(_row(("How many cats are there?", "Two.")))
    assert not has_count_turn(_row(("What color is the cat?", "Black.")))


def test_the_first_count_turn_is_replaced_in_place_and_later_ones_dropped():
    row = _row(
        ("What color is the fridge?", "White."),
        ("How many bananas are there?", "Seven."),
        ("Where is the cat?", "On the left."),
        ("How many cups are there?", "Two."),
    )
    turn = count_turn(506045, {"dog": 2}, 2, seed=0)
    out = replace_count_turns(row, turn)
    m = out["messages"]
    assert m[0:2] == row["messages"][0:2]
    assert m[2]["content"] == turn["question"] and m[3]["content"] == turn["answer"]
    assert m[4:6] == row["messages"][4:6]
    assert len(m) == 6
    assert out["count_turn"] == turn["meta"]
    assert row["messages"][3]["content"] == "Seven."  # input left untouched


def test_count_turns_are_dropped_when_nothing_is_eligible():
    row = _row(("What color is the fridge?", "White."), ("How many bananas are there?", "Seven."))
    out = replace_count_turns(row, None)
    assert out["messages"] == row["messages"][0:2]
    assert "count_turn" not in out


def test_a_count_only_conversation_with_nothing_eligible_leaves_the_corpus():
    row = _row(("How many bananas are there?", "Seven."))
    assert replace_count_turns(row, None) is None


def test_index_instances_names_categories_for_wanted_images_only():
    data = {
        "categories": [{"id": 18, "name": "dog"}],
        "annotations": [
            {"image_id": 5, "category_id": 18, "area": BIG, "iscrowd": 0},
            {"image_id": 6, "category_id": 18, "area": BIG, "iscrowd": 0},
        ],
    }
    assert index_instances(data, {5}) == {5: [_ann("dog")]}
