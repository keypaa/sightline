"""Checkpoints: contents, atomic writes, exact resume, and refusing old schedules."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.unit.tiny_trainer import (
    make_batches,
    make_trainer,
    tiny_model,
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
