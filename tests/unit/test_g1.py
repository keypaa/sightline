"""G1 evaluation with a tiny reader: subsets, controls, partners and the full run."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from sightline import g1
from sightline.generate import generate_new_tokens
from sightline.projector import Projector

VOCAB, HIDDEN, PLACEHOLDER = 128, 32, 5


def tiny_model() -> AutoModelForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return AutoModelForCausalLM.from_config(cfg).eval()


def fake_reader(decode=lambda ids: "red"):
    model = tiny_model()
    tok = SimpleNamespace(eos_token_id=None, pad_token_id=0)

    def prompt_ids(question, n_visual, device):
        return torch.tensor([[PLACEHOLDER] * n_visual + [11, 12, 13]])

    return SimpleNamespace(
        model=model,
        tok=tok,
        placeholder_id=PLACEHOLDER,
        embedding=model.get_input_embeddings().weight,
        decode=decode,
        prompt_ids=prompt_ids,
    )


def test_sample_subset_is_reproducible_and_covers_the_list() -> None:
    ordered = [f"c{i % 8}" for i in range(64)]
    picked = g1.sample_subset(ordered, 16, seed=0)
    assert len(picked) == 16
    assert picked == g1.sample_subset(ordered, 16, seed=0)
    assert len(set(picked)) > 1
    assert g1.sample_subset(ordered, None) == ordered


def test_exact_match_reports_every_task() -> None:
    answerer = g1.Answerer(fake_reader())
    examples = [
        SimpleNamespace(task="color", answer="red"),
        SimpleNamespace(task="shape", answer="square"),
    ]
    prompts = [torch.tensor([[PLACEHOLDER, 11, 12, 13]])] * 2
    features = torch.randn(2, 1, HIDDEN)
    projector = Projector(HIDDEN, HIDDEN)
    assert g1.exact_match(answerer, projector, examples, features, prompts) == {
        "color": 1.0,
        "shape": 0.0,
    }


def test_answer_breakdown_splits_by_answer_value() -> None:
    examples = [SimpleNamespace(task="count", answer=a) for a in ("1", "1", "5", "5")]
    breakdown = g1.answer_breakdown(examples, [0, 1, 2, 3], [True, False, False, False])
    assert breakdown == {"1": 0.5, "5": 0.0}


def test_no_tokens_answer_decodes_only_the_new_tokens() -> None:
    reader = fake_reader(decode=lambda ids: " ".join(str(int(i)) for i in ids))
    prompt = torch.tensor([[101, 102, 103, 104]])
    answer = g1.Answerer(reader, parser=lambda s: s).text_only(prompt)
    new = generate_new_tokens(
        reader.model,
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=8,
        eos_token_id=None,
        pad_token_id=0,
    )
    assert answer == reader.decode(new[0])
    assert not answer.startswith("101 102 103 104")


def _examples(answers, task="color"):
    return [SimpleNamespace(task=task, answer=a) for a in answers]


def test_mismatched_partners_differ_in_answer_and_vary() -> None:
    examples = _examples([f"c{i % 8}" for i in range(64)])
    indices = list(range(64))
    partners = g1.mismatched_partners(examples, indices, seed=0)
    assert set(partners) == set(indices)
    for i, j in partners.items():
        assert j != i
        assert examples[j].answer != examples[i].answer
    assert len(set(partners.values())) >= len(indices) // 2
    assert partners == g1.mismatched_partners(examples, indices, seed=0)
    assert partners != g1.mismatched_partners(examples, indices, seed=1)


def test_mismatched_partner_falls_back_to_self_only_without_another_answer() -> None:
    partners = g1.mismatched_partners(_examples(["red"] * 3), [0, 1, 2], seed=0)
    assert partners == {0: 0, 1: 1, 2: 2}


def test_run_g1_scores_every_control_for_every_task() -> None:
    tower = SimpleNamespace(device=torch.device("cpu"), encode=lambda images: torch.ones(1, 2, 4))
    examples = [
        SimpleNamespace(task=task, answer=answer, question="q?", image=None)
        for task, answers in (("color", "red blue"), ("shape", "red box"), ("count", "1 2"))
        for answer in answers.split()
    ]
    projectors = (Projector(4, HIDDEN), Projector(4, HIDDEN))
    result = g1.run_g1(g1.Answerer(fake_reader()), tower, projectors, examples, canvas=8, seed=0)
    assert list(result["per_task"]) == list(g1.TASKS)
    for task in g1.TASKS:
        assert set(result["per_task"][task]) == set(g1.CONTROLS)
        assert all(len(v) == 2 for v in result["per_task"][task].values())
    assert result["per_task"]["color"]["correct"] == [True, False]
    assert result["mismatched_partner_seed"] == 0
    assert isinstance(result["g1_pass"], bool)


def test_debug_generations_reports_expected_and_got() -> None:
    tower = SimpleNamespace(device=torch.device("cpu"), encode=lambda images: torch.ones(1, 2, 4))
    examples = _examples(["red", "blue"])
    for e in examples:
        e.question, e.image = "q?", None
    lines = g1.debug_generations(
        g1.Answerer(fake_reader()), tower, Projector(4, HIDDEN), examples, 2
    )
    assert len(lines) == 2
    assert all("got='red'" in line for line in lines)
