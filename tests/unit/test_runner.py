"""The runner end to end on CPU, with a tiny reader and a fake tower."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from sightline import runner
from sightline.config import load_config
from sightline.freezing import freeze, parameter_hashes
from sightline.train import Batch

VOCAB, HIDDEN, WIDTH, PLACEHOLDER, N_VISUAL = 64, 16, 8, 5, 2


def tiny_reader():
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        Qwen3Config(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            tie_word_embeddings=True,
        )
    ).eval()
    freeze(model)
    return SimpleNamespace(
        model=model,
        tok=SimpleNamespace(eos_token_id=None, pad_token_id=0),
        placeholder_id=PLACEHOLDER,
        hidden_size=HIDDEN,
        embedding=model.get_input_embeddings().weight,
        decode=lambda ids: "red",
        prompt_ids=lambda q, n, device: torch.tensor([[PLACEHOLDER] * n + [11, 12]]),
    )


def batch(seed: int) -> Batch:
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[PLACEHOLDER] * N_VISUAL + [11, 12, 20, 21]])
    labels = torch.tensor([[-100] * (N_VISUAL + 2) + [20, 21]])
    return Batch(ids, torch.randn(1, N_VISUAL, WIDTH, generator=g), labels, n_supervised=2)


def session(tmp_path: Path, monkeypatch, *overrides: str) -> runner.Session:
    monkeypatch.chdir(tmp_path)
    cfg = load_config(
        None,
        [
            "run_name=t",
            "training.micro_batch=1",
            "training.global_batch=2",
            "training.max_steps=3",
            "training.warmup_steps=1",
            "training.lr=1e-3",
            "training.progress_every=0",
            *overrides,
        ],
    )
    reader = tiny_reader()
    examples = [
        SimpleNamespace(task="color", answer=a, question="q?", image=None) for a in ("red", "blue")
    ]
    tower = SimpleNamespace(
        device=torch.device("cpu"), width=WIDTH, encode=lambda imgs: torch.ones(1, N_VISUAL, WIDTH)
    )
    dataset = SimpleNamespace(train=examples, test=examples)
    frozen = parameter_hashes(reader.model)
    return runner.Session(cfg, reader, tower, dataset, [batch(0), batch(1)], frozen, "cpu")


def metrics(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_trainer_is_seeded_and_takes_its_widths_from_the_modules(tmp_path, monkeypatch) -> None:
    s = session(tmp_path, monkeypatch)
    a, b = s.trainer(), s.trainer()
    assert all(
        torch.equal(x, y)
        for x, y in zip(
            a.projector.state_dict().values(), b.projector.state_dict().values(), strict=True
        )
    )
    assert (a.projector.input_width, a.projector.reader_width) == (WIDTH, HIDDEN)
    assert a.micro_batches_per_step == 2
    facts = s.runtime(a.projector)
    assert facts["n_visual_tokens"] == N_VISUAL
    assert facts["effective_global_batch"] == 2


def test_train_writes_checkpoint_record_and_loss_summary(tmp_path, monkeypatch) -> None:
    s = session(tmp_path, monkeypatch, "eval.after_train=false", "training.log_every=1")
    summary = runner.train(s)
    assert summary["steps"] == 3
    assert s.cfg.checkpoint.exists()
    record = json.loads((s.cfg.experiment_dir / "run.json").read_text())
    assert record["config"]["training"]["lr"] == 1e-3
    events = [m["event"] for m in metrics(s.cfg.experiment_dir / "metrics.jsonl")]
    assert events.count("m1b_step") == 3
    assert events[-2:] == ["frozen_hash", "m1b_train"]


def test_resume_continues_from_the_checkpoint(tmp_path, monkeypatch) -> None:
    s = session(tmp_path, monkeypatch, "eval.after_train=false")
    runner.train(s)
    longer = session(tmp_path, monkeypatch, "eval.after_train=false", "training.max_steps=5")
    assert runner.MODES["resume"](longer)["steps"] == 5


def test_eval_runs_g1_on_the_saved_projector(tmp_path, monkeypatch) -> None:
    s = session(tmp_path, monkeypatch, "eval.after_train=false")
    runner.train(s)
    result = runner.evaluate(session(tmp_path, monkeypatch))
    assert result["per_task"]["color"]["correct"] == [True, False]
    events = metrics(s.cfg.experiment_dir / "metrics.jsonl")
    g1_event = [m for m in events if m["event"] == "g1"][-1]
    assert (g1_event["eval_split"], g1_event["parser"], g1_event["seed"]) == ("test", "exact", 0)


def test_eval_every_scores_the_fixed_subset(tmp_path, monkeypatch) -> None:
    s = session(tmp_path, monkeypatch, "eval.after_train=false", "eval.every=2")
    runner.train(s)
    acc = [m for m in metrics(s.cfg.experiment_dir / "metrics.jsonl") if m["event"] == "m1b_acc"]
    assert [m["step"] for m in acc] == [2]


def test_probe_reports_timing_and_identity(tmp_path, monkeypatch, capsys) -> None:
    s = session(tmp_path, monkeypatch, "probe.steps=2", "probe.warmup=1")
    result = runner.probe(s)
    assert result["steps"] == 2
    assert len(result["identity"]["losses"]) == 3
    assert json.loads(capsys.readouterr().out.split("\n", 1)[1])["steps"] == 2


def test_sweep_trains_once_per_lr(tmp_path, monkeypatch) -> None:
    rows = runner.sweep(session(tmp_path, monkeypatch, "training.sweep_lrs=[1e-4, 1e-3]"))
    assert [r["lr"] for r in rows] == [1e-4, 1e-3]
    assert all(r["steps"] == 3 for r in rows)


def test_changed_reader_weight_fails_the_frozen_check(tmp_path, monkeypatch) -> None:
    s = session(tmp_path, monkeypatch, "eval.after_train=false")
    with torch.no_grad():
        next(s.reader.model.parameters()).add_(1.0)
    with pytest.raises(AssertionError):
        runner.train(s)
