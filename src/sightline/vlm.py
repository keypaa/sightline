"""A model that sees: the frozen reader, the frozen tower and an exported projector.

    model = SightlineVLM.from_pretrained("exports/<name>", device="cuda")
    model.generate(image, "What color is the shape?")

Answers go through ``generate_with_image``, the path G1 evaluation uses, so the
model answers exactly as it was evaluated. No speed switch is ever applied here.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from sightline.config import Config
from sightline.export import load_projector_file, read_export
from sightline.freezing import freeze
from sightline.generate import generate_with_image
from sightline.projector import build_projector
from sightline.reader import Reader, load_reader
from sightline.vision import VisionTower, load_tower


class SightlineVLM:
    def __init__(
        self, cfg: Config, reader: Reader, tower: VisionTower, projector, manifest: dict
    ) -> None:
        self.cfg, self.reader, self.tower, self.manifest = cfg, reader, tower, manifest
        self.projector = projector
        for module in (reader.model, tower.model, projector):
            freeze(module)

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cuda") -> SightlineVLM:
        manifest, cfg = read_export(path)
        reader = load_reader(cfg.reader, device)
        tower = load_tower(cfg.tower, device)
        projector = build_projector(cfg.projector, tower.width, reader.hidden_size)
        load_projector_file(path, projector, manifest)
        return cls(cfg, reader, tower, projector.to(device), manifest)

    @property
    def device(self) -> torch.device:
        return self.tower.device

    def generate(self, image: Image.Image, prompt: str, max_new_tokens: int = 64) -> str:
        """Greedy answer to ``prompt`` about ``image``; the token count comes from the tower."""

        features = self.tower.encode([image])
        prompt_ids = self.reader.prompt_ids(prompt, features.shape[1], self.device)
        return generate_with_image(
            self.reader, self.projector, prompt_ids, features, max_new_tokens
        )
