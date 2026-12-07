"""Speed switches must be reversible and leave the reader's maths unchanged."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from sightline.speed import SPEED_SWITCHES, apply_speed


def tiny_model() -> AutoModelForCausalLM:
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def test_fused_rmsnorm_matches_the_reference_and_is_reversible() -> None:
    model = tiny_model()
    ids = torch.randint(0, 64, (2, 10), generator=torch.Generator().manual_seed(1))
    reference = logits(model, ids)

    apply_speed(model, {"fused_rmsnorm"})
    fused = logits(model, ids)
    assert torch.allclose(fused, reference, rtol=1e-5, atol=1e-5)

    apply_speed(model, set())
    assert torch.equal(logits(model, ids), reference)


def test_unknown_switch_is_rejected() -> None:
    model = tiny_model()
    try:
        apply_speed(model, {"no_such_switch"})
    except ValueError as error:
        assert "no_such_switch" in str(error)
    else:
        raise AssertionError("an unknown switch was accepted")
    assert "fused_rmsnorm" in SPEED_SWITCHES


def test_compile_switch_is_reversible(monkeypatch) -> None:
    import sightline.speed as speed

    # The eager backend exercises the switch without a C++ toolchain; the CUDA run
    # uses inductor.
    monkeypatch.setattr(speed, "COMPILE_BACKEND", "eager")
    model = tiny_model()
    ids = torch.randint(0, 64, (2, 10), generator=torch.Generator().manual_seed(2))
    reference = logits(model, ids)

    apply_speed(model, {"compile_reader"})
    assert "forward" in model.__dict__
    assert torch.allclose(logits(model, ids), reference, rtol=1e-5, atol=1e-5)

    apply_speed(model, set())
    assert "forward" not in model.__dict__
    assert torch.equal(logits(model, ids), reference)


def test_eager_removes_every_switch_and_restores_the_same_objects() -> None:
    from sightline.speed import apply_speed, eager

    model = tiny_model()
    apply_speed(model, {"compile_reader", "fused_rmsnorm"})
    before = {m: m.__dict__["forward"] for m in model.modules() if "forward" in m.__dict__}
    assert before
    with eager(model):
        assert not any("forward" in m.__dict__ for m in model.modules())
    after = {m: m.__dict__["forward"] for m in model.modules() if "forward" in m.__dict__}
    assert after == before
    apply_speed(model, set())
