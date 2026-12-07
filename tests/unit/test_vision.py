from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sightline.config import TowerConfig
from sightline.vision import TOWERS, load_tower

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = {
    "k3": ROOT / "artifacts/k3_vision_f831ab66.safetensors",
    "k26": ROOT / "artifacts/k26_vision_7eb5002f.safetensors",
}


def test_registry_names() -> None:
    assert set(TOWERS) == {"k3", "k26"}


def test_unknown_tower_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown tower"):
        load_tower(TowerConfig(name="clip"))


def test_unknown_attention_is_rejected() -> None:
    with pytest.raises(ValueError, match="attn_backend"):
        load_tower(TowerConfig(attn_backend="sdpa"))


@pytest.mark.parametrize(("name", "width"), [("k3", 4096), ("k26", 4608)])
def test_width_and_token_count_are_read_from_the_tower(name: str, width: int) -> None:
    if not WEIGHTS[name].exists():
        pytest.skip(f"{WEIGHTS[name].name} not extracted")
    tower = load_tower(TowerConfig(name=name, weights=str(WEIGHTS[name])))
    assert tower.width == width
    assert tower.tokens_for(Image.new("RGB", (448, 448))) == 256
    assert not tower.model.training
