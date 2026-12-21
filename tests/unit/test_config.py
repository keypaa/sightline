from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from sightline.config import Config, ConfigError, TrainingConfig, apply_override, load_config

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ROOT / "configs" / "m1_qwen3_k3.json"


def test_shipped_m1_config_is_the_recorded_recipe() -> None:
    """LR from DECISIONS/0056, speed stack from 0058, the rest from the Baseten reference."""

    cfg = load_config(SHIPPED)
    t = cfg.training
    assert t.lr == pytest.approx(3e-5)
    assert t.speed == ("compile_reader",)
    assert (t.micro_batch, t.global_batch, t.warmup_steps, t.max_steps) == (8, 128, 50, 2048)
    assert (t.weight_decay, t.betas, t.grad_clip) == (0.1, (0.9, 0.95), 1.0)
    assert cfg.reader.revision == "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    assert cfg.reader.chat_template_kwargs == {"enable_thinking": False}
    assert set(cfg.reader.chat_template_sha256) == {"tokenizer_sha256", "rendered_sha256"}
    assert (cfg.tower.name, cfg.tower.revision) == (
        "k3",
        "f831ab66814297da540d832a5235f8e904f29d06",
    )


def test_shipped_config_round_trips_exactly() -> None:
    data = json.loads(SHIPPED.read_text())
    assert Config.from_dict(data).to_dict() == data


def test_overrides_parse_json_values_and_keep_bare_strings() -> None:
    cfg = load_config(
        SHIPPED,
        [
            "training.lr=1e-4",
            "training.speed=[]",
            "eval.limit=30",
            "run_name=probe",
            "eval.limit=null",
        ],
    )
    assert cfg.training.lr == pytest.approx(1e-4)
    assert cfg.training.speed == ()
    assert cfg.run_name == "probe"
    assert cfg.eval.limit is None


def test_override_creates_a_missing_section() -> None:
    data: dict = {}
    apply_override(data, "probe.steps=5")
    assert load_config(None, ["probe.steps=5"]).probe.steps == data["probe"]["steps"] == 5


@pytest.mark.parametrize("item", ["training.lr", "=3", "training.bogus=1", "bogus=1"])
def test_bad_override_is_rejected(item: str) -> None:
    with pytest.raises(ConfigError):
        load_config(SHIPPED, [item])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_allowed_seeds(seed: int) -> None:
    assert TrainingConfig(seed=seed).seed == seed


@pytest.mark.parametrize("seed", [3, 42])
def test_other_seeds_are_rejected(seed: int) -> None:
    with pytest.raises(ConfigError):
        TrainingConfig(seed=seed)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"global_batch": 10, "micro_batch": 4},
        {"lr": 0.0},
        {"sweep_lrs": (1e-4, -1.0)},
        {"betas": (0.9, 1.0)},
        {"autocast": "int8"},
    ],
)
def test_invalid_training_values_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ConfigError):
        TrainingConfig(**kwargs)


def test_output_paths_follow_run_name_and_seed() -> None:
    cfg = load_config(None, ["run_name=m1", "training.seed=2"])
    assert cfg.experiment_dir == Path("experiments/m1/seed2")
    assert cfg.checkpoint == Path("artifacts/m1/seed2/projector.pt")


def test_no_seed_42_in_source() -> None:
    pattern = re.compile(r"seed\s*[:=]\s*42\b")
    for sub in ("src", "tools", "configs"):
        for path in (ROOT / sub).rglob("*.py"):
            assert not pattern.search(path.read_text()), path


def test_g0_config_is_the_m1_recipe_on_the_overfit_set() -> None:
    """DECISIONS/0061: G0 keeps the M1 recipe (LR 3e-5) and changes only data, steps, batch."""

    m1 = load_config(SHIPPED).to_dict()
    g0 = load_config(ROOT / "configs" / "g0_qwen3_k3.json").to_dict()
    changed = {
        (section, key)
        for section, values in g0.items()
        if isinstance(values, dict)
        for key in values
        if values[key] != m1[section][key]
    }
    assert changed == {
        ("data", "name"),
        ("training", "max_steps"),
        ("training", "global_batch"),
        ("eval", "every"),
    }
    assert (g0["run_name"], g0["data"]["name"]) == ("g0", "g0_synthetic")
    assert (g0["training"]["max_steps"], g0["training"]["global_batch"]) == (500, 32)
    assert g0["training"]["lr"] == m1["training"]["lr"] == 3e-5


def test_m2a_config_trains_on_the_gated_corpus_with_a_pinned_k26() -> None:
    """DECISIONS/0083: the cap-3 split (0082), and K2.6 fetched from its hub copy (0029)."""

    cfg = load_config(ROOT / "configs" / "m2a_qwen3-4b_k26.json")
    assert cfg.data.split == "train_cap3"
    assert cfg.tower.hub_repo == "keypa/MoonViT-3D-K2.6-7eb5002f"
    assert cfg.tower.hub_revision == "6e7ab72afe4d8bd00ecbb18522b4a22eb371fe31"
    assert cfg.tower.sha256 == "ca1eeae268857ad13b2212d7781e5aa38fe13987a4a43c808b6487694bde4132"
    assert cfg.training.sweep_lrs == (1e-5, 3e-5, 1e-4, 3e-4)
    t = cfg.training
    assert (t.save_every, t.global_batch, t.max_steps, t.speed) == (250, 32, 1500, ())


def test_start_from_defaults_to_none_and_refuses_recalibration() -> None:
    # DECISIONS/0112: a carried output scale is never recalibrated.
    from sightline.config import ConfigError, ProjectorConfig

    assert ProjectorConfig().start_from is None
    ProjectorConfig(start_from="a.pt", calibrate_output_scale=False)
    with pytest.raises(ConfigError):
        ProjectorConfig(start_from="a.pt", calibrate_output_scale=True)
