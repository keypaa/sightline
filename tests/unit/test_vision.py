from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sightline.config import TowerConfig
from sightline.vision import PAD_COLOUR, TOWERS, letterbox, load_tower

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


# Letterbox (DECISIONS/0071): real images reach the tower on the fixed canvas.


def test_letterbox_leaves_a_canvas_sized_image_untouched() -> None:
    image = Image.new("RGB", (448, 448), (10, 20, 30))
    assert letterbox(image, 448) is image


@pytest.mark.parametrize("size", [(640, 480), (480, 640), (100, 300), (1000, 1000)])
def test_letterbox_fits_the_long_side_and_pads_the_rest(size: tuple[int, int]) -> None:
    out = letterbox(Image.new("RGB", size, (255, 0, 0)), 448)
    assert out.size == (448, 448)
    w, h = size
    scale = 448 / max(w, h)
    inner_w, inner_h = round(w * scale), round(h * scale)
    left, top = (448 - inner_w) // 2, (448 - inner_h) // 2
    assert out.getpixel((left + inner_w // 2, top + inner_h // 2)) == (255, 0, 0)
    if inner_w < 448:
        assert out.getpixel((0, 224)) == PAD_COLOUR
    if inner_h < 448:
        assert out.getpixel((224, 0)) == PAD_COLOUR


@pytest.mark.parametrize("name", ["k3", "k26"])
def test_letterboxed_photos_give_the_canvas_token_count(name: str) -> None:
    if not WEIGHTS[name].exists():
        pytest.skip(f"{WEIGHTS[name].name} not extracted")
    tower = load_tower(TowerConfig(name=name, weights=str(WEIGHTS[name])))
    for size in [(640, 480), (480, 640)]:
        assert tower.tokens_for(Image.new("RGB", size)) == 256


# DECISIONS/0096: Kimi's own resize, no letterbox, in_patch_limit 1024.


def test_kimi_resize_grid_matches_kimis_own_function() -> None:
    from sightline.vision import tower_processor
    from sightline.vision_k25.media_utils import navit_resize_image

    cfg = TowerConfig(name="k26", canvas=None, in_patch_limit=1024)
    processor = tower_processor(cfg)
    image = Image.new("RGB", (640, 428), (10, 20, 30))
    batch = processor.preprocess([{"type": "image", "image": image}], return_tensors="pt")
    expected = navit_resize_image(640, 428, 14, 2, 1024, 512, None)
    _, height, width = batch["grid_thws"][0].tolist()
    assert height * 14 == expected["new_height"] + expected["pad_height"]
    assert width * 14 == expected["new_width"] + expected["pad_width"]
    # The snapshot's documented case: about 280 merged tokens for a 640x428 photo.
    assert 250 <= (height // 2) * (width // 2) <= 300


def test_the_default_limit_is_kimis_own() -> None:
    from sightline.vision import tower_processor

    processor = tower_processor(TowerConfig(name="k26"))
    assert processor.media_proc_cfg["in_patch_limit"] == 16384


def test_canvas_none_is_allowed_and_zero_is_not() -> None:
    TowerConfig(canvas=None)
    with pytest.raises(ValueError):
        TowerConfig(canvas=0)
