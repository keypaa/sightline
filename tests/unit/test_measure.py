"""Precision reference, fp32 gate, run fingerprint and kernel categories."""

from __future__ import annotations

from types import SimpleNamespace

from transformers import Qwen3Config

from sightline import measure
from sightline.projector import Projector


def test_kernel_category() -> None:
    assert measure.kernel_category("ampere_bf16_gemm_128x64") == "matmul"
    assert measure.kernel_category("flash_fwd_kernel") == "attention"
    assert measure.kernel_category("Memcpy DtoD") == "memory"
    assert measure.kernel_category("triton_poi_fused_add") == "other"


def test_identity_fingerprint_matches_identical_runs_and_catches_one_bit() -> None:
    """The optimisation loop accepts a change only if this fingerprint is unchanged."""

    import torch

    def fake_trainer(seed: int) -> SimpleNamespace:
        torch.manual_seed(seed)
        projector = Projector(input_width=8, reader_width=4)
        return SimpleNamespace(projector=projector, losses=[1.5, 0.25])

    a, b = fake_trainer(0), fake_trainer(0)
    assert measure.identity_fingerprint(a) == measure.identity_fingerprint(b)
    assert measure.identity_fingerprint(a)["losses"] == [1.5, 0.25]

    with torch.no_grad():
        weight = b.projector.fc2.weight
        weight.view(-1).view(torch.int32)[0] ^= 1
    assert measure.identity_fingerprint(a) != measure.identity_fingerprint(b)


def test_fp32_reference_runs_in_fp32_and_restores_every_bit() -> None:
    import torch
    from transformers import AutoModelForCausalLM

    from sightline.train import Batch

    model = AutoModelForCausalLM.from_config(
        Qwen3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    ).to(torch.bfloat16)
    before = {k: (v.dtype, v.clone()) for k, v in model.state_dict().items()}
    buffers = {k: v.dtype for k, v in model.named_buffers()}
    batch = Batch(
        torch.zeros(1, 3, dtype=torch.long),
        torch.ones(1, 2, 4, dtype=torch.bfloat16),
        torch.zeros(1, 3, dtype=torch.long),
    )
    trainer = SimpleNamespace(
        batches=[batch, batch], dtype=torch.bfloat16, _indices=lambda step: [1]
    )

    with measure.fp32_reference(trainer, model):
        assert all(p.dtype == torch.float32 for p in model.parameters())
        assert trainer.dtype == torch.float32
        assert trainer.batches[1].features.dtype == torch.float32
        assert trainer.batches[0] is batch

    assert trainer.dtype == torch.bfloat16
    assert trainer.batches[1] is batch
    for k, v in model.state_dict().items():
        assert v.dtype == before[k][0]
        assert torch.equal(v, before[k][1])
    assert {k: v.dtype for k, v in model.named_buffers()} == buffers


def test_fp32_gate_applies_the_adopted_thresholds() -> None:
    base = [0.229, 0.232, 0.232]
    ok = measure.fp32_gate(baseline_grad=base, candidate_grad=[0.25, 0.25], candidate_loss_rel=4e-3)
    assert ok == {"grad": True, "loss": True, "pass": True}
    assert not measure.fp32_gate(baseline_grad=base, candidate_grad=[0.26], candidate_loss_rel=0.0)[
        "grad"
    ]
    assert not measure.fp32_gate(baseline_grad=base, candidate_grad=[0.2], candidate_loss_rel=6e-3)[
        "loss"
    ]
