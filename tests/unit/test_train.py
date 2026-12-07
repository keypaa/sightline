from __future__ import annotations

import math
from pathlib import Path
from statistics import median

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from sightline.projector import Projector
from sightline.train import Batch, Trainer

VOCAB = 128
HIDDEN = 32
PLACEHOLDER = 5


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


def make_batches(seed: int, n_micro: int, micro_batch: int = 4, seq_len: int = 6) -> list[Batch]:
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(n_micro):
        input_ids = torch.randint(0, VOCAB, (micro_batch, seq_len), generator=generator)
        input_ids[input_ids == PLACEHOLDER] = 0
        input_ids[:, 2] = PLACEHOLDER
        features = torch.randn(micro_batch, 1, HIDDEN, generator=generator)
        labels = input_ids.clone()
        labels[:, :3] = -100
        batches.append(Batch(input_ids, features, labels))
    return batches


def make_trainer(model: AutoModelForCausalLM, batches: list[Batch]) -> Trainer:
    torch.manual_seed(123)
    projector = Projector(input_width=HIDDEN, reader_width=HIDDEN)
    return Trainer(
        model,
        projector,
        batches,
        micro_batches_per_step=2,
        base_lr=1e-3,
        warmup_steps=5,
        max_steps=110,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
    )


def test_resume_reproduces_next_10_losses(tmp_path: Path) -> None:
    model = tiny_model()
    batches = make_batches(seed=0, n_micro=110 * 2)

    continuous = make_trainer(model, batches)
    continuous.train(max_steps=110)

    trainer = make_trainer(model, batches)
    trainer.train(max_steps=100)
    checkpoint = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(checkpoint)

    resumed = make_trainer(model, batches)
    resumed.load_checkpoint(checkpoint)
    resumed.train(max_steps=110)

    assert len(resumed.losses) == 10
    for got, expected in zip(resumed.losses, continuous.losses[100:110], strict=True):
        assert got == pytest.approx(expected, abs=1e-6)


def test_determinism() -> None:
    model = tiny_model()
    batches = make_batches(seed=1, n_micro=5 * 2)
    first = make_trainer(model, batches)
    second = make_trainer(model, batches)
    first.train(max_steps=5)
    second.train(max_steps=5)
    assert first.losses == second.losses


def test_checkpoint_contains_required_state(tmp_path: Path) -> None:
    model = tiny_model()
    batches = make_batches(seed=2, n_micro=2 * 2)
    trainer = make_trainer(model, batches)
    trainer.train(max_steps=2)
    checkpoint = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(checkpoint)
    state = torch.load(checkpoint, weights_only=False)
    for key in ("projector", "optimizer", "scheduler", "step", "rng"):
        assert key in state
    assert state["step"] == 2


def test_gradient_accumulation_matches_single_batch() -> None:
    model = tiny_model()
    generator = torch.Generator().manual_seed(7)
    input_ids = torch.randint(0, VOCAB, (8, 6), generator=generator)
    input_ids[input_ids == PLACEHOLDER] = 0
    input_ids[:, 2] = PLACEHOLDER
    features = torch.randn(8, 1, HIDDEN, generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    full = Batch(input_ids, features, labels)

    torch.manual_seed(123)
    single_projector = Projector(input_width=HIDDEN, reader_width=HIDDEN)
    single = Trainer(
        model,
        single_projector,
        [full],
        micro_batches_per_step=1,
        base_lr=1e-3,
        warmup_steps=0,
        max_steps=1,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
    )
    single.train(max_steps=1)
    single_grad = single_projector.fc1.weight.grad.clone()

    small = [Batch(input_ids[i : i + 4], features[i : i + 4], labels[i : i + 4]) for i in (0, 4)]
    torch.manual_seed(123)
    accumulated_projector = Projector(input_width=HIDDEN, reader_width=HIDDEN)
    accumulated = Trainer(
        model,
        accumulated_projector,
        small,
        micro_batches_per_step=2,
        base_lr=1e-3,
        warmup_steps=0,
        max_steps=1,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
    )
    accumulated.train(max_steps=1)
    accumulated_grad = accumulated_projector.fc1.weight.grad.clone()

    assert torch.allclose(single_grad, accumulated_grad, atol=1e-5)


def test_cycle_reuses_batches() -> None:
    model = tiny_model()
    projector = Projector(input_width=HIDDEN, reader_width=HIDDEN)
    batches = make_batches(seed=3, n_micro=2)
    trainer = Trainer(
        model,
        projector,
        batches,
        micro_batches_per_step=2,
        base_lr=1e-3,
        warmup_steps=0,
        max_steps=4,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
        cycle=True,
    )
    trainer.train(max_steps=4)
    assert trainer.step == 4
    assert len(trainer.losses) == 4
    assert all(math.isfinite(loss) for loss in trainer.losses)


def test_probe_reports_step_time_and_memory() -> None:
    model = tiny_model()
    batches = make_batches(seed=5, n_micro=4)
    trainer = make_trainer(model, batches)
    trainer.max_steps = 32
    trainer.cycle = True

    report = trainer.probe(3, warmup=2)

    assert trainer.step == 5
    assert len(trainer.losses) == 5
    assert report["steps"] == 3
    assert report["warmup"] == 2
    assert report["step_s"] > 0.0
    # The median resists one-off stalls such as a recompile in a timed step.
    assert report["median_step_s"] == pytest.approx(median(list(trainer.step_times)[-3:]), abs=1e-4)
    assert report["max_step_s"] == pytest.approx(max(list(trainer.step_times)[-3:]), abs=1e-4)
    assert report["loss_first"] == trainer.losses[2]
    assert report["loss_last"] == trainer.losses[4]
    assert report["peak_gpu_memory_mb"] is None

    with pytest.raises(ValueError):
        trainer.probe(0)


def test_on_step_callback_reports_progress() -> None:
    model = tiny_model()
    batches = make_batches(seed=7, n_micro=4)
    seen: list[dict] = []

    trainer = make_trainer(model, batches)
    trainer.cycle = True
    trainer.on_step = seen.append
    trainer.train(max_steps=3)

    assert [s["step"] for s in seen] == [1, 2, 3]
    assert all(math.isfinite(s["loss"]) for s in seen)
    assert all(s["step_s"] > 0.0 for s in seen)
    assert [s["step_times"] for s in seen] == [1, 2, 3]
    assert len(trainer.step_times) == 3


def test_trimming_logits_leaves_the_loss_and_gradients_unchanged() -> None:
    model = tiny_model()
    batches = make_batches(seed=11, n_micro=2)

    torch.manual_seed(123)
    full = Trainer(
        model,
        Projector(input_width=HIDDEN, reader_width=HIDDEN),
        batches,
        micro_batches_per_step=2,
        base_lr=1e-3,
        warmup_steps=0,
        max_steps=2,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
        cycle=True,
        trim_logits=False,
    )
    torch.manual_seed(123)
    trimmed = Trainer(
        model,
        Projector(input_width=HIDDEN, reader_width=HIDDEN),
        batches,
        micro_batches_per_step=2,
        base_lr=1e-3,
        warmup_steps=0,
        max_steps=2,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
        cycle=True,
        trim_logits=True,
    )

    full.train(max_steps=2)
    trimmed.train(max_steps=2)

    assert trimmed.losses == pytest.approx(full.losses, abs=1e-5)
    for a, b in zip(
        full.projector.state_dict().values(),
        trimmed.projector.state_dict().values(),
        strict=True,
    ):
        assert torch.allclose(a, b, atol=1e-6)


def test_trimmed_logits_are_shorter_than_the_sequence() -> None:
    model = tiny_model()
    batches = make_batches(seed=12, n_micro=2)
    trainer = make_trainer(model, batches)
    trainer.cycle = True
    trainer.trim_logits = True

    labels = batches[0].labels
    supervised = int((labels != -100).sum(dim=1).max())

    captured = {}
    original = trainer._logits

    def spy(spliced, attention_mask, labels, n_supervised=None):
        out = original(spliced, attention_mask, labels, n_supervised)
        captured["seq"] = spliced.shape[1]
        captured["logits"] = out.shape[1]
        captured["n_supervised"] = n_supervised
        return out

    trainer._logits = spy
    trainer.train_step()

    assert captured["logits"] == supervised + 1
    assert captured["logits"] < captured["seq"]


def test_batch_level_answer_length_avoids_a_device_sync() -> None:
    """n_supervised is computed on the host, so training never reads the labels."""

    model = tiny_model()
    batches = [
        Batch(b.input_ids, b.features, b.labels, n_supervised=2)
        for b in make_batches(seed=13, n_micro=2)
    ]

    trainer = make_trainer(model, batches)
    trainer.cycle = True
    trainer.trim_logits = True

    captured = {}
    original = trainer._logits

    def spy(spliced, attention_mask, labels, n_supervised=None):
        captured["n_supervised"] = n_supervised
        return original(spliced, attention_mask, labels, n_supervised)

    trainer._logits = spy
    trainer.train_step()

    assert captured["n_supervised"] == 2


def test_grad_norm_is_tracked_only_when_asked() -> None:
    model = tiny_model()
    batches = make_batches(seed=21, n_micro=4)

    quiet = make_trainer(model, batches)
    quiet.cycle = True
    quiet.on_step = lambda info: captured.setdefault("quiet", info)
    captured: dict = {}
    quiet.train(max_steps=1)
    assert captured["quiet"]["grad_norm"] is None

    loud = make_trainer(model, batches)
    loud.cycle = True
    loud.track_grad_norm = True
    loud.on_step = lambda info: captured.__setitem__("loud", info)
    loud.train(max_steps=1)
    assert captured["loud"]["grad_norm"] > 0.0
    assert loud.recent_grad_norm() == captured["loud"]["grad_norm"]


def test_save_checkpoint_is_atomic(tmp_path: Path) -> None:
    model = tiny_model()
    batches = make_batches(seed=9, n_micro=4)
    trainer = make_trainer(model, batches)
    trainer.cycle = True
    trainer.train(max_steps=2)

    path = tmp_path / "nested" / "projector.pt"
    trainer.save_checkpoint(path)

    assert path.exists()
    assert not (tmp_path / "nested" / "projector.pt.tmp").exists()

    restored = make_trainer(model, batches)
    restored.load_checkpoint(path)
    assert restored.step == 2


def test_load_state_dict_accepts_a_checkpoint_without_rng() -> None:
    model = tiny_model()
    batches = make_batches(seed=8, n_micro=4)
    donor = make_trainer(model, batches)
    donor.cycle = True
    donor.train(max_steps=2)
    state = {k: v for k, v in donor.state_dict().items() if k != "rng"}

    fresh = make_trainer(model, batches)
    fresh.cycle = True
    fresh.load_state_dict(state)

    assert fresh.step == 2
    for trained, restored in zip(
        donor.projector.state_dict().values(),
        fresh.projector.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(trained, restored)


@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
def test_optimizer_lr_follows_the_schedule_not_its_square() -> None:
    """The LR the optimizer applies equals warmup_cosine_lr, after LambdaLR composes it.

    LambdaLR multiplies the optimizer's base LR by the lambda, so the lambda must be
    a multiplier. Testing warmup_cosine_lr alone did not catch a squared LR.
    """

    from sightline.scheduler import warmup_cosine_lr

    model = tiny_model()
    batches = make_batches(seed=9, n_micro=2)
    projector = Projector(input_width=HIDDEN, reader_width=HIDDEN)
    trainer = Trainer(
        model,
        projector,
        batches,
        micro_batches_per_step=1,
        base_lr=1e-3,
        warmup_steps=10,
        max_steps=100,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
    )

    seen = {}
    for step in range(101):
        if step in (0, 9, 10, 100):
            seen[step] = trainer.optimizer.param_groups[0]["lr"]
        trainer.scheduler.step()

    for step, lr in seen.items():
        assert lr == pytest.approx(warmup_cosine_lr(step, 100, 10, 1e-3), rel=1e-9, abs=1e-15)


def test_resume_refuses_a_checkpoint_from_the_squared_lr_schedule() -> None:
    model = tiny_model()
    batches = make_batches(seed=10, n_micro=4)
    donor = make_trainer(model, batches)
    donor.cycle = True
    donor.train(max_steps=2)
    state = {k: v for k, v in donor.state_dict().items() if k != "lr_schedule"}

    fresh = make_trainer(model, batches)
    with pytest.raises(ValueError, match="lr_schedule"):
        fresh.load_state_dict(state)


@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
def test_on_step_reports_the_lr_applied_at_that_step() -> None:
    """The step callback carries the LR used for the update, so metrics can show it."""

    from sightline.scheduler import warmup_cosine_lr

    model = tiny_model()
    batches = make_batches(seed=11, n_micro=2)
    projector = Projector(input_width=HIDDEN, reader_width=HIDDEN)
    seen: list[float] = []
    trainer = Trainer(
        model,
        projector,
        batches,
        micro_batches_per_step=1,
        base_lr=1e-3,
        warmup_steps=10,
        max_steps=20,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        placeholder_id=PLACEHOLDER,
        cycle=True,
        on_step=lambda info: seen.append(info["lr"]),
    )
    trainer.train(max_steps=3)
    expected = [warmup_cosine_lr(s, 20, 10, 1e-3) for s in range(3)]
    assert seen == pytest.approx(expected, rel=1e-9)


def test_frozen_reader_gets_no_grads_and_trains_the_projector_the_same() -> None:
    """Freezing the reader skips its weight gradients without changing the projector's.

    The projector's gradient flows through the reader's activations, not its weights,
    so frozen and unfrozen runs give the same losses.
    """

    from sightline.freezing import assert_frozen, freeze, parameter_hashes

    batches = make_batches(seed=13, n_micro=6)

    unfrozen = tiny_model()
    torch.manual_seed(0)
    frozen = tiny_model()
    frozen.load_state_dict(unfrozen.state_dict())
    freeze(frozen)
    before = parameter_hashes(frozen)

    reference = make_trainer(unfrozen, batches)
    reference.train(max_steps=3)
    trainer = make_trainer(frozen, batches)
    trainer.train(max_steps=3)

    assert all(p.grad is None for p in frozen.parameters())
    assert any(p.grad is not None for p in trainer.projector.parameters())
    assert trainer.losses == pytest.approx(reference.losses, rel=1e-6)
    assert_frozen(frozen, before)


def test_loss_and_grad_matches_the_first_train_step_and_changes_nothing() -> None:
    """The gradient check uses the train step's own code path and leaves no trace."""

    batches = make_batches(seed=17, n_micro=4)
    model = tiny_model()
    trainer = make_trainer(model, batches)
    before = {k: v.clone() for k, v in trainer.projector.state_dict().items()}

    loss, grad = trainer.loss_and_grad(step=0)

    assert trainer.step == 0
    assert all(p.grad is None or not p.grad.any() for p in trainer.projector.parameters())
    for k, v in trainer.projector.state_dict().items():
        assert torch.equal(v, before[k])

    captured = {}
    original = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm):
        params = list(params)
        captured["grad"] = torch.cat([p.grad.reshape(-1) for p in params]).clone()
        return original(params, max_norm)

    torch.nn.utils.clip_grad_norm_ = spy
    try:
        trainer.train(max_steps=1)
    finally:
        torch.nn.utils.clip_grad_norm_ = original
    assert loss == trainer.losses[0]
    assert torch.equal(grad, captured["grad"])
