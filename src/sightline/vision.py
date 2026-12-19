"""Frozen vision towers, chosen by name.

``TOWERS`` maps a name to the vendored code of a MoonViT tower (config, model and
processor classes). ``load_tower`` builds the tower from the pinned configuration
and the extracted weights. The output width and the token count are read from the
tower, never hard-coded.

The vendored eager attention builds a full ``(L, L)`` mask over the packed token
sequence, so a multi-image batch would be quadratic in the total token count.
``encode`` therefore runs one image per forward; the output is still
``(batch, tokens, width)``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch
from PIL import Image
from safetensors.torch import load_file

from sightline.config import TowerConfig
from sightline.io import file_sha256

ALLOWED_ATTENTION = ("eager", "flash_attention_2")

PAD_COLOUR = (128, 128, 128)
"""Letterbox padding: the towers' normalisation mean (0.5), so padding is near zero (0071)."""


def letterbox(image: Image.Image, canvas: int) -> Image.Image:
    """Fit ``image`` inside a ``canvas`` square, keeping its aspect ratio (DECISIONS/0071).

    A canvas-sized image is returned as it is, so M1, G0 and the G1 blank control see
    exactly what they saw before. Anything else is resized (bicubic) so its long side is
    ``canvas``, then centred on a ``PAD_COLOUR`` square. The token count is then the
    canvas's, whatever the photo's shape.
    """

    if image.size == (canvas, canvas):
        return image
    width, height = image.size
    scale = canvas / max(width, height)
    inner = (max(1, round(width * scale)), max(1, round(height * scale)))
    out = Image.new("RGB", (canvas, canvas), PAD_COLOUR)
    out.paste(
        image.convert("RGB").resize(inner, Image.Resampling.BICUBIC),
        ((canvas - inner[0]) // 2, (canvas - inner[1]) // 2),
    )
    return out


@dataclass(frozen=True)
class TowerCode:
    package: ModuleType
    config_class: type
    processor_class: type


def _k3() -> TowerCode:
    from sightline import vision_k3
    from sightline.vision_k3.configuration_kimi_k3 import KimiK3Config
    from sightline.vision_k3.kimi_k3_vision_processing import KimiK3VisionProcessor

    return TowerCode(vision_k3, KimiK3Config, KimiK3VisionProcessor)


def _k26() -> TowerCode:
    from sightline import vision_k25
    from sightline.vision_k25.configuration_kimi_k25 import KimiK25Config
    from sightline.vision_k25.kimi_k25_vision_processing import KimiK25VisionProcessor

    return TowerCode(vision_k25, KimiK25Config, KimiK25VisionProcessor)


TOWERS = {"k3": _k3, "k26": _k26}


class VisionTower:
    def __init__(
        self, model: torch.nn.Module, processor, vt_config, *, device, dtype, canvas: int = 448
    ) -> None:
        self.canvas = canvas
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = model.to(device=self.device, dtype=dtype).eval()
        self.processor = processor
        self.merge_kernel_size = tuple(vt_config.merge_kernel_size)
        self.patch_size = vt_config.patch_size
        kernel_h, kernel_w = self.merge_kernel_size
        # Merged patches concatenate kernel_h * kernel_w hidden vectors.
        self.width = vt_config.hidden_size * kernel_h * kernel_w

    def n_visual_tokens(self, grid_thws: torch.Tensor) -> int:
        """Merged token count for the first image in ``grid_thws``."""

        _, height, width = (int(v) for v in grid_thws[0].tolist())
        kernel_h, kernel_w = self.merge_kernel_size
        return (height // kernel_h) * (width // kernel_w)

    def tokens_for(self, image: Image.Image) -> int:
        return self.n_visual_tokens(self.preprocess([image])[1])

    def prepare(self, image: Image.Image) -> Image.Image:
        """Letterboxed to the canvas, or as it is when the processor resizes (canvas None)."""

        image = image if self.canvas is None else letterbox(image, self.canvas)
        return image.convert("RGB")

    def preprocess(self, images: Sequence[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        medias = [{"type": "image", "image": self.prepare(image)} for image in images]
        batch = self.processor.preprocess(medias, return_tensors="pt")
        pixel_values = batch["pixel_values"].to(device=self.device, dtype=self.dtype)
        return pixel_values, batch["grid_thws"].to(device=self.device)

    def cpu_inputs(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        """The processor's pixels and grid for one image, on the host (safe in a thread)."""

        batch = self.processor.preprocess(
            [{"type": "image", "image": self.prepare(image)}], return_tensors="pt"
        )
        return batch["pixel_values"], batch["grid_thws"]

    def encode_inputs(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        """``(tokens, width)`` merged features from ``cpu_inputs``."""

        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            features = self.model(pixel_values, grid_thws.to(self.device))
        return features[0].reshape(features[0].shape[0], -1)

    def encode_one(self, image: Image.Image) -> torch.Tensor:
        """``(tokens, width)`` merged features of one image; tokens vary when canvas is None."""

        return self.encode_inputs(*self.cpu_inputs(image))

    def encode(self, images: Sequence[Image.Image]) -> torch.Tensor:
        return torch.stack([self.encode_one(image) for image in images], dim=0)


def _tower_state(weights: str | Path) -> dict[str, torch.Tensor]:
    prefix = "vision_tower."
    state = load_file(str(weights))
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def tower_weights(cfg: TowerConfig, download=None) -> Path:
    """The local weights file, else the pinned hub copy with its SHA-256 checked (0065)."""

    local = Path(cfg.weights)
    if local.exists() or cfg.hub_repo is None:
        return local
    if download is None:
        from huggingface_hub import hf_hub_download as download
    path = Path(download(cfg.hub_repo, local.name, revision=cfg.hub_revision))
    digest = file_sha256(path)
    if digest != cfg.sha256:
        raise RuntimeError(f"{path}: SHA-256 {digest} does not match the pinned {cfg.sha256}")
    return path


def tower_processor(cfg: TowerConfig, code: TowerCode | None = None):
    """The tower's own image processor, with ``in_patch_limit`` overridden when set."""

    code = code or TOWERS[cfg.name]()
    path = Path(code.package.__file__).parent / "preprocessor_config.json"
    preprocessor = json.loads(path.read_text())
    if cfg.in_patch_limit is not None:
        preprocessor["media_proc_cfg"]["in_patch_limit"] = cfg.in_patch_limit
    return code.processor_class.from_dict(preprocessor)


def load_tower(cfg: TowerConfig, device="cpu") -> VisionTower:
    if cfg.name not in TOWERS:
        raise ValueError(f"unknown tower {cfg.name!r}; choose from {sorted(TOWERS)}")
    if cfg.attn_backend not in ALLOWED_ATTENTION:
        raise ValueError(f"tower attn_backend must be one of {ALLOWED_ATTENTION}")
    code = TOWERS[cfg.name]()
    code_dir = Path(code.package.__file__).parent
    vt_config = code.package.VisionTowerConfig(
        code.config_class.from_pretrained(str(code_dir)).vision_config
    )
    vt_config._attn_implementation = cfg.attn_backend
    model = code.package.MoonViT3dPretrainedModel(vt_config)
    missing, unexpected = model.load_state_dict(_tower_state(tower_weights(cfg)), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"tower weights: {len(missing)} missing, {len(unexpected)} unexpected")
    processor = tower_processor(cfg, code)
    return VisionTower(
        model,
        processor,
        vt_config,
        device=device,
        dtype=getattr(torch, cfg.dtype),
        canvas=cfg.canvas,
    )
