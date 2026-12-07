"""Export a trained projector as a self-describing model directory, and read it back.

An export holds only what was trained, plus everything needed to rebuild the rest:

- ``projector.safetensors``: the projector in fp32, ``output_scale`` included;
- ``sightline.json``: the format, the run's own config (reader and tower pinned by
  revision, the tower also by SHA-256 and a hub copy), the widths read from the
  loaded modules, the projector's SHA-256, the source run and its G1 result;
- ``README.md``: the model card.

The frozen reader and tower are never copied: they are fetched by their pins.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from sightline.config import Config
from sightline.io import file_sha256, read_jsonl
from sightline.model_card import model_card

FORMAT = "sightline-export-1"
PROJECTOR_FILE = "projector.safetensors"
MANIFEST_FILE = "sightline.json"
CARD_FILE = "README.md"


class ExportError(ValueError):
    """Raised when a run cannot be exported or an export does not check out."""


def _last(events: list[dict], name: str) -> dict:
    found = [e for e in events if e.get("event") == name]
    if not found:
        raise ExportError(f"no {name!r} event in the run's metrics; run the G1 evaluation first")
    return found[-1]


def _g1_evidence(events: list[dict]) -> dict:
    g1, raw = _last(events, "g1"), _last(events, "g1_raw")
    return {
        "g1_pass": g1["g1_pass"],
        "eval_split": g1["eval_split"],
        "parser": g1["parser"],
        "report": g1["report"],
        "answer_breakdown": g1["answer_breakdown"],
        "correct": {task: data["correct"] for task, data in raw["per_task"].items()},
    }


def _selection(events: list[dict]) -> dict | None:
    found = [e for e in events if e.get("event") == "select_result"]
    return found[-1] if found else None


def write_export(cfg: Config, out: str | Path) -> dict:
    """Write the export of ``cfg``'s evaluated projector, from its run record."""

    out = Path(out)
    run = json.loads((cfg.experiment_dir / "run.json").read_text())
    events = read_jsonl(cfg.experiment_dir / "metrics.jsonl", missing_ok=False)
    state = torch.load(cfg.evaluated_checkpoint, weights_only=False)
    tensors = {k: v.detach().float().contiguous().cpu() for k, v in state["projector"].items()}
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / PROJECTOR_FILE))
    manifest = {
        "format": FORMAT,
        "config": run["config"],
        "runtime": run["runtime"],
        "projector": {
            "file": PROJECTOR_FILE,
            "sha256": file_sha256(out / PROJECTOR_FILE),
            "step": state["step"],
            "shapes": {k: list(v.shape) for k, v in tensors.items()},
        },
        "source": {
            "run_id": run["run_id"],
            "code": run["code"],
            "seed": run["seed"],
            "gpu_hours": run["gpu_hours"],
            "checkpoint": str(cfg.evaluated_checkpoint),
        },
        "selection": _selection(events),
        "g1": _g1_evidence(events),
    }
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    (out / CARD_FILE).write_text(model_card(manifest))
    return manifest


def read_export(path: str | Path) -> tuple[dict, Config]:
    manifest = json.loads((Path(path) / MANIFEST_FILE).read_text())
    if manifest.get("format") != FORMAT:
        raise ExportError(f"{path}: format {manifest.get('format')!r}, expected {FORMAT!r}")
    return manifest, Config.from_dict(manifest["config"])


def load_projector_file(path: str | Path, projector: torch.nn.Module, manifest: dict) -> None:
    """Load the exported weights strictly, after checking their SHA-256."""

    file = Path(path) / manifest["projector"]["file"]
    digest = file_sha256(file)
    if digest != manifest["projector"]["sha256"]:
        raise ExportError(f"{file}: SHA-256 {digest} does not match the manifest")
    projector.load_state_dict(load_file(str(file)), strict=True)


def compare_correct(expected: dict[str, list[bool]], got: dict[str, list[bool]]) -> dict:
    """Item-by-item agreement of two runs' correct/incorrect lists, per task."""

    tasks = sorted(set(expected) | set(got))
    differing = {
        task: [
            i
            for i, (a, b) in enumerate(zip(expected.get(task, []), got.get(task, []), strict=False))
            if a != b
        ]
        for task in tasks
    }
    same_length = all(len(expected.get(t, [])) == len(got.get(t, [])) for t in tasks)
    return {
        "identical": same_length and not any(differing.values()),
        "same_length": same_length,
        "differing_items": differing,
        "accuracy": {t: sum(got.get(t, [])) / max(len(got.get(t, [])), 1) for t in tasks},
    }
