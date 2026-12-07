"""Run configuration: one JSON file chooses the reader, tower, projector, data and training.

The dataclasses are the single source of truth at runtime. ``load_config`` reads a
JSON file, applies dotted ``key=value`` overrides (values parsed as JSON, else kept
as strings), and validates. Unknown keys raise, so a typo never silently falls back
to a default. Values that depend on a loaded checkpoint (widths, token counts) are
not configured; the runner reads them from the modules and records them.
"""

from __future__ import annotations

import json
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

ALLOWED_SEEDS = (0, 1, 2)
ALLOWED_DTYPES = ("bfloat16", "float16", "float32")
ALLOWED_SPLITS = ("train", "val", "test")


class ConfigError(ValueError):
    """Raised when a configuration value is invalid or unknown."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ConfigError(message)


def _dtype(name: str, value: str) -> None:
    require(value in ALLOWED_DTYPES, f"{name} must be one of {ALLOWED_DTYPES}, got {value!r}")


@dataclass(frozen=True)
class ReaderConfig:
    model_id: str = "Qwen/Qwen3-1.7B"
    revision: str = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    # Used instead of the hub when it holds a config.json.
    local_dir: str | None = "artifacts/models/Qwen3-1.7B"
    dtype: str = "bfloat16"
    attn_backend: str = "sdpa"
    image_token: str = "<|image_pad|>"
    chat_template_kwargs: dict[str, Any] = field(default_factory=lambda: {"enable_thinking": False})
    # Recorded with every run; pinned by the golden-prompt test.
    chat_template_sha256: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _dtype("reader.dtype", self.dtype)


@dataclass(frozen=True)
class TowerConfig:
    name: str = "k3"
    revision: str = "f831ab66814297da540d832a5235f8e904f29d06"
    weights: str = "artifacts/k3_vision_f831ab66.safetensors"
    dtype: str = "bfloat16"
    attn_backend: str = "eager"
    canvas: int = 448

    def __post_init__(self) -> None:
        _dtype("tower.dtype", self.dtype)
        require(self.canvas > 0, f"tower.canvas must be positive, got {self.canvas}")


@dataclass(frozen=True)
class ProjectorConfig:
    name: str = "mlp2"
    # None means the tower's merged width.
    hidden_width: int | None = None
    # Match the output RMS to the reader's embedding RMS before training.
    calibrate_output_scale: bool = True

    def __post_init__(self) -> None:
        width = self.hidden_width
        require(width is None or width > 0, f"projector.hidden_width must be positive, got {width}")


@dataclass(frozen=True)
class DataConfig:
    name: str = "m1_synthetic"
    # The benchmark split is fixed; the training seed only orders it.
    seed: int = 0


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 0
    lr: float = 3e-5
    micro_batch: int = 8
    global_batch: int = 128
    warmup_steps: int = 50
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    max_steps: int = 2048
    autocast: str = "bfloat16"
    speed: tuple[str, ...] = ()
    trim_logits: bool = True
    track_grad_norm: bool = False
    progress_every: int = 10
    log_every: int = 0
    save_every: int = 200
    sweep_lrs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        require(self.seed in ALLOWED_SEEDS, f"seed {self.seed} is not allowed; use {ALLOWED_SEEDS}")
        require(self.micro_batch >= 1, f"training.micro_batch must be >= 1, got {self.micro_batch}")
        require(
            self.global_batch % self.micro_batch == 0,
            f"training.global_batch ({self.global_batch}) must be a multiple of "
            f"micro_batch ({self.micro_batch})",
        )
        require(self.lr > 0 and all(lr > 0 for lr in self.sweep_lrs), "learning rates must be > 0")
        require(self.warmup_steps >= 0, f"training.warmup_steps must be >= 0: {self.warmup_steps}")
        require(self.max_steps > 0, f"training.max_steps must be positive, got {self.max_steps}")
        require(self.grad_clip > 0, f"training.grad_clip must be positive, got {self.grad_clip}")
        require(
            len(self.betas) == 2 and all(0.0 <= b < 1.0 for b in self.betas),
            f"training.betas must be two values in [0, 1), got {self.betas}",
        )
        _dtype("training.autocast", self.autocast)


@dataclass(frozen=True)
class EvalConfig:
    split: str = "test"
    limit: int | None = None
    # Greedy exact match on a fixed 64-example training subset every N steps.
    every: int = 0
    # Print N expected-vs-generated answers instead of the full G1 evaluation.
    debug_generations: int = 0
    after_train: bool = True

    def __post_init__(self) -> None:
        require(self.split in ALLOWED_SPLITS, f"eval.split must be one of {ALLOWED_SPLITS}")


@dataclass(frozen=True)
class ProbeConfig:
    steps: int = 20
    warmup: int = 2
    profile: bool = False
    precision_repeats: int = 3
    # Extra speed stack to measure in precision mode, beside each single switch.
    precision_stack: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    run_name: str = "m1"
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    tower: TowerConfig = field(default_factory=TowerConfig)
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return _build(cls, data)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible: tuples become lists."""

        return json.loads(json.dumps(asdict(self)))

    @property
    def experiment_dir(self) -> Path:
        return Path("experiments") / self.run_name / f"seed{self.training.seed}"

    @property
    def checkpoint(self) -> Path:
        return Path("artifacts") / self.run_name / f"seed{self.training.seed}" / "projector.pt"


def _convert(target: Any, value: Any) -> Any:
    if is_dataclass(target):
        return _build(target, value)
    if typing.get_origin(target) is tuple:
        return tuple(value)
    return value


def _build(cls: type, data: Any) -> Any:
    require(isinstance(data, dict), f"{cls.__name__} expects a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    unknown = set(data) - {f.name for f in fields(cls)}
    require(not unknown, f"unknown field(s) for {cls.__name__}: {sorted(unknown)}")
    return cls(**{name: _convert(hints[name], value) for name, value in data.items()})


def _parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_override(data: dict[str, Any], item: str) -> None:
    """Set ``a.b.c=value`` in a nested dict, creating sections as needed."""

    key, sep, text = item.partition("=")
    require(bool(sep) and bool(key), f"override must look like key=value, got {item!r}")
    *sections, leaf = key.split(".")
    node = data
    for section in sections:
        node = node.setdefault(section, {})
        require(isinstance(node, dict), f"{key}: {section} is not a section")
    node[leaf] = _parse_value(text)


def load_config(path: str | Path | None = None, overrides: typing.Iterable[str] = ()) -> Config:
    data = json.loads(Path(path).read_text()) if path is not None else {}
    for item in overrides:
        apply_override(data, item)
    return Config.from_dict(data)
