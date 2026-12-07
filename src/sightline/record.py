"""Run records.

Every run writes a ``run.json`` and a ``metrics.jsonl``. A result without a run
record does not exist, so the record is written before training starts and the
metrics file is appended to as the run progresses.

The config section is the resolved ``Config`` the run used. Facts read from the
loaded modules (widths, token counts, attention backends) go in ``runtime``.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sightline.config import Config

SCHEMA_VERSION = "0.2"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def find_repo(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def git_state(repo: Path) -> dict[str, Any]:
    """Commit, branch and dirty flag, or nulls when this is not a checkout.

    Runs outside the repository happen (a Modal container mounts the source but
    has no .git). Returning nulls keeps the record honest: an invented commit
    hash would be worse than a missing one.
    """

    try:
        commit = _git(repo, "rev-parse", "HEAD")
        branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "branch": None, "dirty": None, "note": "not a git checkout"}
    return {"commit": commit, "branch": branch, "dirty": bool(status.strip())}


def library_versions() -> dict[str, str]:
    import torch
    import transformers

    def version(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "missing"

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": version("tokenizers"),
        "safetensors": version("safetensors"),
        "numpy": version("numpy"),
        "huggingface_hub": version("huggingface-hub"),
    }


def cuda_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "arch_list": torch.cuda.get_arch_list(),
    }
    if info["cuda_available"] and info["device_count"]:
        info["device_name"] = torch.cuda.get_device_name(0)
    return info


def make_run_id(repo: Path) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        commit = _git(repo, "rev-parse", "HEAD")[:7]
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "nogit"
    return f"{stamp}-{commit}"


class RunRecord:
    def __init__(
        self,
        root: str | Path,
        *,
        config: Config | None = None,
        runtime: dict[str, Any] | None = None,
        outcome: str = "pending",
        gpu_hours: float = 0.0,
        dry_run: bool = False,
        run_id: str | None = None,
        repo: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = (config or Config()).to_dict()
        self.runtime = runtime or {}
        self.outcome = outcome
        self.gpu_hours = gpu_hours
        self.dry_run = dry_run
        self.repo = find_repo(Path(repo) if repo is not None else Path.cwd())
        self.run_id = run_id or make_run_id(self.repo)
        # Fixed here so a record rewritten at the end of a run keeps its start time.
        self.created_utc = datetime.now(UTC).isoformat()
        self.run_path = self.root / "run.json"
        self.metrics_path = self.root / "metrics.jsonl"

    def payload(self) -> dict[str, Any]:
        reader, tower = self.config["reader"], self.config["tower"]
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "created_utc": self.created_utc,
            "dry_run": self.dry_run,
            "code": git_state(self.repo),
            "config": self.config,
            "runtime": self.runtime,
            "models": {
                "reader": {k: reader[k] for k in ("model_id", "revision", "dtype")},
                "tower": {k: tower[k] for k in ("name", "revision", "weights", "dtype")},
            },
            "chat_template": {
                **reader["chat_template_sha256"],
                **reader["chat_template_kwargs"],
            },
            "seed": self.config["training"]["seed"],
            "environment": {**library_versions(), **cuda_info()},
            "attention_backend": self.runtime.get("reader_attn", reader["attn_backend"]),
            "tower_attention_backend": self.runtime.get("tower_attn", tower["attn_backend"]),
            "dtypes": {
                "reader": reader["dtype"],
                "tower": tower["dtype"],
                "projector": "float32",
                "optimizer_state": "float32",
                "autocast": self.config["training"]["autocast"],
            },
            "metrics_path": self.metrics_path.name,
            "gpu_hours": self.gpu_hours,
            "outcome": self.outcome,
        }

    def write(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self.metrics_path.touch(exist_ok=True)
        self.run_path.write_text(json.dumps(self.payload(), indent=2, sort_keys=True) + "\n")
        return self.run_path

    def append_metric(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
