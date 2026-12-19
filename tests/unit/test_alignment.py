"""Token-alignment init (DECISIONS/0096, paper Eq. 4): shared vocabulary, fit, fold."""

from __future__ import annotations

import base64

import pytest
import torch

from sightline import alignment as a


def test_parse_tiktoken_reads_base64_and_rank_in_file_order() -> None:
    text = "\n".join(
        f"{base64.b64encode(raw).decode()} {rank}" for raw, rank in [(b"a", 0), (b" b", 1)]
    )
    assert list(a.parse_tiktoken(text + "\n").items()) == [(b"a", 0), (b" b", 1)]


def test_shared_vocab_maps_bytes_to_surface_forms_and_keeps_the_first_id() -> None:
    b2u = a.byte_surface()
    ranks = {b"a": 0, b" b": 1, b"zz": 2}
    # " b" is "Ġb" in byte-level BPE; "zz" is not in the target vocabulary.
    qwen = {"a": 10, "Ġb": 11, "q": 12}
    kimi_ids, qwen_ids = a.shared_vocab(ranks, qwen, b2u)
    # Sorted by surface form, as the snapshot does: "a" < "Ġb".
    assert kimi_ids.tolist() == [0, 1]
    assert qwen_ids.tolist() == [10, 11]


def test_fit_recovers_an_exact_affine_map() -> None:
    g = torch.Generator().manual_seed(0)
    src = torch.randn(400, 6, generator=g)
    w_true, c_true = torch.randn(3, 6, generator=g), torch.randn(3, generator=g)
    tgt = src @ w_true.T + c_true
    fit = a.fit_affine(src, tgt)
    assert torch.allclose(fit.weight, w_true, atol=1e-3)
    assert torch.allclose(fit.bias, c_true, atol=1e-3)
    assert fit.relative_mse == pytest.approx(0.0, abs=1e-6)
    assert fit.mean_cosine == pytest.approx(1.0, abs=1e-5)


def test_fold_equals_the_map_applied_after_the_source_output_layer() -> None:
    g = torch.Generator().manual_seed(1)
    w_out, b_out = torch.randn(6, 5, generator=g), torch.randn(6, generator=g)
    fit = a.Fit(torch.randn(3, 6, generator=g), torch.randn(3, generator=g), 0.0, 1.0)
    weight, bias = a.fold(fit, w_out, b_out)
    z = torch.randn(4, 5, generator=g)
    expected = (z @ w_out.T + b_out) @ fit.weight.T + fit.bias
    assert torch.allclose(z @ weight.T + bias, expected, atol=1e-5)


def test_init_state_keeps_kimis_first_layers_and_retargets_the_last() -> None:
    kimi = {
        "mm_projector.pre_norm.weight": torch.ones(2),
        "mm_projector.pre_norm.bias": torch.zeros(2),
        "mm_projector.proj.0.weight": torch.eye(8),
        "mm_projector.proj.0.bias": torch.zeros(8),
        "mm_projector.proj.2.weight": torch.randn(6, 8),
        "mm_projector.proj.2.bias": torch.randn(6),
    }
    fit = a.Fit(torch.randn(3, 6), torch.randn(3), 0.0, 1.0)
    state = a.init_state(kimi, fit)
    assert set(state) == {
        f"{m}.{p}" for m in ("pre_norm", "fc1", "fc2") for p in ("weight", "bias")
    }
    assert torch.equal(state["fc1.weight"], torch.eye(8))
    assert state["fc2.weight"].shape == (3, 8)


# DECISIONS/0100: gate 1 references only the 0096 pair.


def test_gate_one_applies_only_to_the_replicated_pair() -> None:
    good = a.Fit(torch.zeros(1), torch.zeros(1), 0.7814, 0.4633)
    checks = a.gate_one(a.GATED_TARGET, 95367, good)
    assert checks == {"shared_tokens": True, "relative_mse": True, "mean_cosine": True}
    assert a.gate_one(a.GATED_TARGET, 95366, good)["shared_tokens"] is False
    off = a.Fit(torch.zeros(1), torch.zeros(1), 0.80, 0.4633)
    assert a.gate_one(a.GATED_TARGET, 95367, off)["relative_mse"] is False
    assert a.gate_one("Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c", 95367, off) is None
