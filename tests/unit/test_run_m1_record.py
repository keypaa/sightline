"""The M1 run record holds the values the run used, not the config defaults."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from transformers import Qwen3Config

from sightline.projector import Projector

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "run_m1.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("run_m1_record", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def args(**overrides) -> SimpleNamespace:
    base = dict(seed=1, lr=3e-5, micro_batch=16, max_steps=1000, lr_sweep=None)
    base.update(overrides)
    return SimpleNamespace(**base)


def test_run_config_records_the_cli_values_not_the_defaults() -> None:
    runner = load_runner()
    config = runner.run_config(
        args(), n_micro_batches=100, reader_attn="sdpa", encoder_attn="eager"
    )
    training = config["training"]
    assert training["lr"] == 3e-5
    assert training["micro_batch"] == 16
    assert training["max_steps"] == 1000
    assert training["seeds"] == [1]
    assert training["warmup_steps"] == runner.TRAIN_HPARAMS["warmup_steps"]
    assert training["global_batch"] == 16 * 8
    assert config["reader"]["attn_backend"] == "sdpa"
    assert config["encoder"]["attn_backend"] == "eager"
    assert config["run_args"]["lr"] == 3e-5


def test_run_config_global_batch_is_capped_by_the_number_of_batches() -> None:
    runner = load_runner()
    config = runner.run_config(
        args(micro_batch=8), n_micro_batches=4, reader_attn="sdpa", encoder_attn="eager"
    )
    assert config["training"]["global_batch"] == 8 * 4


def test_run_config_for_a_sweep_lists_every_lr() -> None:
    runner = load_runner()
    config = runner.run_config(
        args(lr_sweep="1e-5,3e-5"), n_micro_batches=100, reader_attn="sdpa", encoder_attn="eager"
    )
    assert config["training"]["lr"] == [1e-5, 3e-5]


def test_runtime_facts_are_read_from_the_model_and_projector() -> None:
    runner = load_runner()
    model = SimpleNamespace(config=Qwen3Config(hidden_size=64))
    projector = Projector(input_width=96, reader_width=64, hidden_width=48)
    spec = SimpleNamespace(n_tokens=7)
    facts = runner.runtime_facts(model, projector, spec)
    assert facts == {
        "n_visual_tokens": 7,
        "reader_hidden_size": 64,
        "projector_input_width": 96,
        "projector_hidden_width": 48,
        "projector_output_width": 64,
        "derived_at_runtime": True,
    }


def test_freeze_reader_freezes_every_weight_and_returns_hashes() -> None:
    import torch
    from transformers import AutoModelForCausalLM

    runner = load_runner()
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
    )
    model.train()
    hashes = runner.freeze_reader(model)
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert set(hashes) == {name for name, _ in model.named_parameters()}
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    try:
        runner.check_frozen(model, hashes)
    except AssertionError:
        pass
    else:
        raise AssertionError("check_frozen accepted a changed weight")


def test_identity_fingerprint_matches_identical_runs_and_catches_one_bit() -> None:
    """The optimisation loop accepts a change only if this fingerprint is unchanged."""

    import torch

    runner = load_runner()

    def fake_trainer(seed: int) -> SimpleNamespace:
        torch.manual_seed(seed)
        projector = Projector(input_width=8, reader_width=4)
        return SimpleNamespace(projector=projector, losses=[1.5, 0.25])

    a, b = fake_trainer(0), fake_trainer(0)
    assert runner.identity_fingerprint(a) == runner.identity_fingerprint(b)
    assert runner.identity_fingerprint(a)["losses"] == [1.5, 0.25]

    with torch.no_grad():
        weight = b.projector.fc2.weight
        weight.view(-1).view(torch.int32)[0] ^= 1
    assert runner.identity_fingerprint(a) != runner.identity_fingerprint(b)


def test_grad_gate_applies_the_frozen_thresholds() -> None:
    runner = load_runner()
    ok = runner.grad_gate(noise_floor=1e-2, cross=1.5e-2, loss_rel=1e-4, speedup=0.10)
    assert ok == {"grad": True, "loss": True, "speed": True, "pass": True}
    assert not runner.grad_gate(noise_floor=1e-2, cross=2.5e-2, loss_rel=0, speedup=0.1)["pass"]
    assert not runner.grad_gate(noise_floor=1e-2, cross=0, loss_rel=2e-3, speedup=0.1)["pass"]
    assert not runner.grad_gate(noise_floor=1e-2, cross=0, loss_rel=0, speedup=0.02)["pass"]
    # A deterministic baseline (floor 0) falls back to an absolute 1e-3 bound.
    assert runner.grad_gate(noise_floor=0.0, cross=5e-4, loss_rel=0, speedup=0.1)["grad"]
    assert not runner.grad_gate(noise_floor=0.0, cross=2e-3, loss_rel=0, speedup=0.1)["grad"]


def test_fp32_reference_runs_in_fp32_and_restores_every_bit() -> None:
    import torch
    from transformers import AutoModelForCausalLM

    from sightline.train import Batch

    runner = load_runner()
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

    with runner.fp32_reference(trainer, model):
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
    runner = load_runner()
    base = [0.229, 0.232, 0.232]
    ok = runner.fp32_gate(baseline_grad=base, candidate_grad=[0.25, 0.25], candidate_loss_rel=4e-3)
    assert ok == {"grad": True, "loss": True, "pass": True}
    assert not runner.fp32_gate(baseline_grad=base, candidate_grad=[0.26], candidate_loss_rel=0.0)[
        "grad"
    ]
    assert not runner.fp32_gate(baseline_grad=base, candidate_grad=[0.2], candidate_loss_rel=6e-3)[
        "loss"
    ]
