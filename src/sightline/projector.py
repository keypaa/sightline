"""Baseten-style projector.

LayerNorm(input_width) -> Linear(input_width, hidden_width) -> GELU ->
Linear(hidden_width, reader_width). Only this module trains; the reader and
encoder are frozen.

The hidden width defaults to the merged-token width (4096 for MoonViT-V2,
4608 for K2.6). The output width is the reader's hidden size. The parameter
count is derived from the module, not hard-coded.
"""

from __future__ import annotations

import torch
from torch import nn

from sightline.config import ProjectorConfig


class Projector(nn.Module):
    def __init__(
        self,
        input_width: int,
        reader_width: int,
        hidden_width: int | None = None,
        *,
        init: str = "random",
    ) -> None:
        super().__init__()
        if init not in ("random", "embedding_alignment"):
            raise ValueError(f"init must be 'random' or 'embedding_alignment', got {init!r}")
        if init == "embedding_alignment":
            raise NotImplementedError(
                "embedding alignment init is a later ablation; see DECISIONS 0022"
            )

        self.input_width = input_width
        self.reader_width = reader_width
        self.hidden_width = input_width if hidden_width is None else hidden_width
        self.init = init
        self.norm = nn.LayerNorm(input_width)
        self.fc1 = nn.Linear(input_width, self.hidden_width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_width, reader_width)
        self.register_buffer("output_scale", torch.tensor(1.0))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() == 4:
            features = features.reshape(features.shape[0], features.shape[1], -1)
        return self.fc2(self.act(self.fc1(self.norm(features)))) * self.output_scale

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def norm_ratio(self, features: torch.Tensor, embedding_weight: torch.Tensor) -> torch.Tensor:
        """Mean projector-output norm over mean embedding-row norm."""

        output = self(features)
        embedding_norm = embedding_weight.norm(dim=-1).float().mean()
        return output.float().norm(dim=-1).mean() / embedding_norm


def calibrate_output_scale(
    projector: Projector, reference: torch.Tensor, features: torch.Tensor
) -> float:
    """Scale the projector output so its RMS matches a reference tensor's RMS.

    A randomly initialised projector spliced into the image-pad positions produces
    embeddings far larger than the reader's own, which drives the frozen reader
    into an extreme, high-loss region. Setting the output RMS to the reference's
    RMS puts the run in a sane region without hard-coding a constant: both scales
    come from the weights and data in front of us.
    """

    with torch.no_grad():
        produced = projector(features.to(next(projector.parameters()).dtype))
        rms_out = produced.float().pow(2).mean().sqrt().clamp_min(1e-12)
        rms_ref = reference.float().pow(2).mean().sqrt().clamp_min(1e-12)
    scale = float(rms_ref / rms_out)
    projector.output_scale.fill_(scale)
    return scale


class KimiProjector(nn.Module):
    """Kimi's own projector layout, retargeted to another reader (DECISIONS/0096).

    LayerNorm over each merged patch (the tower's per-patch width), then the patches
    are concatenated: Linear(input, input) -> exact GELU -> Linear(input, reader).
    Parameters stay fp32 and the input is cast to them, as in the owner's snapshot;
    there is no output scale. ``init_file`` holds the token-alignment init.
    """

    def __init__(
        self,
        input_width: int,
        reader_width: int,
        hidden_width: int | None = None,
        *,
        init_file: str | None = None,
        merge: int = 4,
    ) -> None:
        super().__init__()
        self.input_width, self.reader_width, self.merge = input_width, reader_width, merge
        self.hidden_width = input_width if hidden_width is None else hidden_width
        self.pre_norm = nn.LayerNorm(input_width // merge, eps=1e-5)
        self.fc1 = nn.Linear(input_width, self.hidden_width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_width, reader_width)
        if init_file is not None:
            from safetensors.torch import load_file

            self.load_state_dict({k: v.float() for k, v in load_file(init_file).items()})

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = features.to(self.fc1.weight.dtype)
        lead = x.shape[:-1]
        x = self.pre_norm(x.reshape(*lead, self.merge, -1)).reshape(*lead, self.input_width)
        return self.fc2(self.act(self.fc1(x)))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


PROJECTORS = {"mlp2": Projector, "kimi_mlp": KimiProjector}


def build_projector(cfg: ProjectorConfig, input_width: int, reader_width: int) -> nn.Module:
    """The configured projector, from the tower's width to the reader's hidden size."""

    if cfg.name not in PROJECTORS:
        raise ValueError(f"unknown projector {cfg.name!r}; choose from {sorted(PROJECTORS)}")
    if cfg.name == "kimi_mlp":
        projector = KimiProjector(
            input_width, reader_width, cfg.hidden_width, init_file=cfg.init_file
        )
    else:
        projector = PROJECTORS[cfg.name](input_width, reader_width, cfg.hidden_width)
    if cfg.start_from is not None:
        state = torch.load(cfg.start_from, weights_only=False, map_location="cpu")
        projector.load_state_dict(state["projector"])  # strict: shapes and scale must match
    return projector
