"""The fixed evaluation subset must be unbiased and the accuracy loop must run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, Qwen3Config

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "run_m1.py"

VOCAB = 128
HIDDEN = 32
PLACEHOLDER = 5


def load_runner():
    spec = importlib.util.spec_from_file_location("run_m1_eval", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tiny_model() -> AutoModelForCausalLM:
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


def test_sample_subset_is_reproducible_and_covers_the_list() -> None:
    runner = load_runner()
    ordered = [f"c{i % 8}" for i in range(64)]

    picked = runner.sample_subset(ordered, 16, seed=0)

    assert len(picked) == 16
    assert picked == runner.sample_subset(ordered, 16, seed=0)
    assert len(set(picked)) > 1


def test_exact_match_reports_every_task() -> None:
    runner = load_runner()
    runner.IMAGE_PAD = PLACEHOLDER
    torch.manual_seed(0)

    class StubTok:
        eos_token_id = 0
        pad_token_id = 0

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "red"

    model = tiny_model()
    projector = runner.Projector(input_width=HIDDEN, reader_width=HIDDEN)

    examples = [
        SimpleNamespace(task="color", answer="red"),
        SimpleNamespace(task="shape", answer="square"),
    ]
    prompts = [
        torch.tensor([[PLACEHOLDER, 11, 12, 13]]),
        torch.tensor([[PLACEHOLDER, 11, 12, 14]]),
    ]
    features = torch.randn(2, 1, HIDDEN)

    accuracy = runner.exact_match(
        model, StubTok(), projector, examples, features, prompts, "cpu", runner.normalise_answer
    )

    assert accuracy == {"color": 1.0, "shape": 0.0}


def test_answer_breakdown_splits_by_answer_value() -> None:
    runner = load_runner()
    examples = [
        SimpleNamespace(task="count", answer="1"),
        SimpleNamespace(task="count", answer="1"),
        SimpleNamespace(task="count", answer="5"),
        SimpleNamespace(task="count", answer="5"),
    ]

    breakdown = runner.answer_breakdown(examples, [0, 1, 2, 3], [True, False, False, False])

    assert breakdown == {"1": 0.5, "5": 0.0}


def test_set_seeds_makes_runs_reproducible_and_distinct() -> None:
    runner = load_runner()

    runner.set_seeds(1)
    first = torch.randn(4)
    runner.set_seeds(1)
    assert torch.equal(first, torch.randn(4))

    runner.set_seeds(2)
    assert not torch.equal(first, torch.randn(4))


def test_parser_choice_selects_the_normaliser() -> None:
    runner = load_runner()

    exact = runner.answer_parser("exact")
    first_line = runner.answer_parser("first-line")

    assert exact("diamond\n```json") == "diamond\n```json"
    assert first_line("diamond\n```json") == "diamond"


def test_unknown_parser_is_rejected() -> None:
    import pytest

    runner = load_runner()

    with pytest.raises(ValueError):
        runner.answer_parser("lenient")


def test_filter_answer_keeps_only_matching_examples() -> None:
    runner = load_runner()
    examples = [
        SimpleNamespace(task="color", answer="magenta"),
        SimpleNamespace(task="color", answer="red"),
        SimpleNamespace(task="color", answer="magenta"),
    ]

    kept = runner.filter_examples(examples, "magenta")

    assert [e.answer for e in kept] == ["magenta", "magenta"]


def test_filter_answer_is_case_insensitive() -> None:
    runner = load_runner()
    examples = [SimpleNamespace(task="color", answer="Magenta")]

    assert runner.filter_examples(examples, "magenta") == examples


class IdsTok:
    """Decodes ids to their numbers, so the test can see which tokens were decoded."""

    eos_token_id = None
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)


def test_no_tokens_answer_decodes_only_the_new_tokens() -> None:
    runner = load_runner()
    torch.manual_seed(0)
    model = tiny_model()
    prompt = torch.tensor([[101, 102, 103, 104]])

    answer = runner.generate_text_answer(model, IdsTok(), prompt, "cpu", parser=lambda s: s)

    new = runner.generate_new_tokens(
        model,
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=8,
        eos_token_id=None,
        pad_token_id=0,
    )
    assert answer == IdsTok().decode(new[0])
    assert not answer.startswith("101 102 103 104")


def _examples(answers):
    return [SimpleNamespace(task="color", answer=a) for a in answers]


def test_mismatched_partners_differ_in_answer_and_vary() -> None:
    runner = load_runner()
    examples = _examples([f"c{i % 8}" for i in range(64)])
    indices = list(range(64))

    partners = runner.mismatched_partners(examples, indices, seed=0)

    assert set(partners) == set(indices)
    for i, j in partners.items():
        assert j != i
        assert examples[j].answer != examples[i].answer
    assert len(set(partners.values())) >= len(indices) // 2
    assert partners == runner.mismatched_partners(examples, indices, seed=0)
    assert partners != runner.mismatched_partners(examples, indices, seed=1)


def test_mismatched_partner_falls_back_to_self_only_without_another_answer() -> None:
    runner = load_runner()
    examples = _examples(["red", "red", "red"])

    partners = runner.mismatched_partners(examples, [0, 1, 2], seed=0)

    assert partners == {0: 0, 1: 1, 2: 2}
