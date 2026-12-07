"""Export, reload and the shared generation path, on CPU with tiny stand-ins."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from sightline import g1
from sightline.config import load_config
from sightline.evaluate import g1_report
from sightline.export import (
    ExportError,
    compare_correct,
    load_projector_file,
    read_export,
    write_export,
)
from sightline.io import file_sha256, write_jsonl
from sightline.projector import Projector
from sightline.vision import tower_weights
from sightline.vlm import SightlineVLM
from tests.unit.test_g1 import HIDDEN, PLACEHOLDER, fake_reader

WIDTH, N_VISUAL = 8, 2
PER_TASK = {
    "color": {
        "correct": [True, True, False, True],
        "blank": [False, True, False, False],
        "mismatched": [False, False, False, False],
        "no_tokens": [False, False, True, False],
        "untrained": [False, False, False, False],
    }
}


def projector() -> Projector:
    torch.manual_seed(0)
    p = Projector(WIDTH, HIDDEN)
    p.output_scale.fill_(0.25)
    return p


def write_run(tmp_path: Path, monkeypatch, *overrides: str):
    """A finished run on disk: record, metrics with G1, and the selected projector."""

    monkeypatch.chdir(tmp_path)
    cfg = load_config(None, ["run_name=t", "eval.select_split=val", "eval.every=1", *overrides])
    run = {
        "config": cfg.to_dict(),
        "runtime": {"n_visual_tokens": N_VISUAL},
        "run_id": "r1",
        "code": {"commit": "abc"},
        "seed": 0,
        "gpu_hours": 0.5,
    }
    cfg.experiment_dir.mkdir(parents=True)
    (cfg.experiment_dir / "run.json").write_text(json.dumps(run))
    report = g1_report(PER_TASK, {"color": 0.125})
    select = {"event": "select_result", "split": "val", "trained_steps": 7}
    select.update(selected_step=3, selected_score=0.9)
    write_jsonl(
        cfg.experiment_dir / "metrics.jsonl",
        [
            select,
            {"event": "g1_raw", "per_task": PER_TASK},
            {"event": "g1", "g1_pass": True, "eval_split": "test", "parser": "exact"}
            | {"report": report, "answer_breakdown": {}},
        ],
    )
    cfg.best_checkpoint.parent.mkdir(parents=True)
    torch.save({"projector": projector().state_dict(), "step": 3}, cfg.best_checkpoint)
    return cfg


def test_export_then_load_gives_identical_tensors_and_config(tmp_path, monkeypatch) -> None:
    cfg = write_run(tmp_path, monkeypatch)
    manifest = write_export(cfg, tmp_path / "out")
    loaded, loaded_cfg = read_export(tmp_path / "out")
    assert loaded_cfg == cfg
    assert loaded == json.loads(json.dumps(manifest))
    fresh = Projector(WIDTH, HIDDEN)
    load_projector_file(tmp_path / "out", fresh, loaded)
    for name, tensor in projector().state_dict().items():
        assert torch.equal(fresh.state_dict()[name], tensor), name
    assert float(fresh.output_scale) == 0.25
    assert loaded["projector"]["step"] == 3
    assert loaded["g1"]["correct"] == {"color": PER_TASK["color"]["correct"]}
    card = (tmp_path / "out" / "README.md").read_text()
    assert "step 3 of 7 trained" in card
    assert "| color | 0.750 | 0.250 | 0.000 | 0.250 | 0.000 | 0.125 | +0.500 |" in card


def test_a_run_without_g1_is_not_exported(tmp_path, monkeypatch) -> None:
    cfg = write_run(tmp_path, monkeypatch)
    write_jsonl(cfg.experiment_dir / "metrics.jsonl", [])
    with pytest.raises(ExportError, match="g1"):
        write_export(cfg, tmp_path / "out")


def exported(tmp_path, monkeypatch) -> tuple[Path, dict]:
    write_export(write_run(tmp_path, monkeypatch), tmp_path / "out")
    return tmp_path / "out", read_export(tmp_path / "out")[0]


def rewrite(out: Path, manifest: dict, tensors: dict) -> None:
    save_file(tensors, str(out / "projector.safetensors"))
    manifest["projector"]["sha256"] = file_sha256(out / "projector.safetensors")


def test_a_missing_tensor_is_refused(tmp_path, monkeypatch) -> None:
    out, manifest = exported(tmp_path, monkeypatch)
    tensors = load_file(str(out / "projector.safetensors"))
    del tensors["output_scale"]
    rewrite(out, manifest, tensors)
    with pytest.raises(RuntimeError, match="output_scale"):
        load_projector_file(out, Projector(WIDTH, HIDDEN), manifest)


def test_a_wrong_shape_is_refused(tmp_path, monkeypatch) -> None:
    out, manifest = exported(tmp_path, monkeypatch)
    tensors = load_file(str(out / "projector.safetensors"))
    tensors["fc2.bias"] = torch.zeros(HIDDEN + 1)
    rewrite(out, manifest, tensors)
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_projector_file(out, Projector(WIDTH, HIDDEN), manifest)


def test_a_changed_file_fails_its_hash(tmp_path, monkeypatch) -> None:
    out, manifest = exported(tmp_path, monkeypatch)
    manifest["projector"]["sha256"] = "0" * 64
    with pytest.raises(ExportError, match="SHA-256"):
        load_projector_file(out, Projector(WIDTH, HIDDEN), manifest)


def test_an_unknown_format_is_refused(tmp_path, monkeypatch) -> None:
    out, manifest = exported(tmp_path, monkeypatch)
    (out / "sightline.json").write_text(json.dumps({**manifest, "format": "other"}))
    with pytest.raises(ExportError, match="format"):
        read_export(out)


def test_the_model_answers_exactly_as_g1_evaluates() -> None:
    # Decoding to the raw ids makes any difference in the generated tokens visible.
    reader = fake_reader(decode=lambda ids: " ".join(str(int(i)) for i in ids))
    reader.hidden_size = HIDDEN
    features = torch.randn(1, N_VISUAL, WIDTH, generator=torch.Generator().manual_seed(1))
    tower = SimpleNamespace(
        model=torch.nn.Identity(), device=torch.device("cpu"), encode=lambda images: features
    )
    model = SightlineVLM(load_config(None), reader, tower, projector(), manifest={})
    prompt = reader.prompt_ids("q", N_VISUAL, "cpu")
    answerer = g1.Answerer(reader, parser=lambda text: text)
    expected = answerer.with_image(model.projector, prompt, features)
    assert model.generate(None, "q", max_new_tokens=g1.MAX_NEW_TOKENS) == expected
    assert len(expected.split()) == g1.MAX_NEW_TOKENS
    assert PLACEHOLDER not in [int(i) for i in expected.split()]


def test_compare_needs_every_item_to_agree() -> None:
    same = compare_correct({"a": [True, False]}, {"a": [True, False]})
    assert same["identical"] and same["accuracy"] == {"a": 0.5}
    one_off = compare_correct({"a": [True, False]}, {"a": [True, True]})
    assert not one_off["identical"] and one_off["differing_items"] == {"a": [1]}
    short = compare_correct({"a": [True, False]}, {"a": [True]})
    assert not short["identical"] and not short["same_length"]


def tower_cfg(tmp_path: Path, digest: str | None):
    pins = ["tower.hub_repo=org/repo", "tower.hub_revision=abc", f"tower.sha256={digest}"]
    return load_config(None, [f"tower.weights={tmp_path / 'local' / 'w.safetensors'}", *pins])


def test_tower_weights_come_from_the_hub_only_when_missing(tmp_path) -> None:
    cached = tmp_path / "cache" / "w.safetensors"
    cached.parent.mkdir()
    cached.write_bytes(b"weights")
    calls = []

    def download(repo, filename, revision):
        calls.append((repo, filename, revision))
        return str(cached)

    cfg = tower_cfg(tmp_path, file_sha256(cached)).tower
    assert tower_weights(cfg, download) == cached
    assert calls == [("org/repo", "w.safetensors", "abc")]
    local = Path(cfg.weights)
    local.parent.mkdir()
    local.write_bytes(b"local")
    assert tower_weights(cfg, download) == local
    assert len(calls) == 1


def test_a_hub_file_with_the_wrong_hash_is_refused(tmp_path) -> None:
    cached = tmp_path / "w.safetensors"
    cached.write_bytes(b"tampered")
    cfg = tower_cfg(tmp_path, "0" * 64).tower
    with pytest.raises(RuntimeError, match="SHA-256"):
        tower_weights(cfg, lambda repo, filename, revision: str(cached))
