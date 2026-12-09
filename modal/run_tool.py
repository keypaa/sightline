"""Run a tool from tools/, or pytest, on a Modal A10G.

The tool's source is uploaded unchanged and its ``main()`` is called, so a Modal
number and a local number come from one code path.

    python3 modal/run_tool.py -- train configs/m1_qwen3_k3.json --mode probe
    python3 modal/run_tool.py -- bench_matmul --tokens 2208
    python3 modal/run_tool.py -- pytest -m slow tests/conformance

Everything after ``--`` is ``<tool> [args...]``. With ``--fetch`` before ``--``, the
files the run wrote under experiments/ are copied back into the local tree; a
local file that already exists is never overwritten. Local checkpoints under
artifacts/m1 and artifacts/m1b, the K2.6 tower weights and the M2a smoke split are added to
the image only if present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [
    "torch==2.13.0",
    "torchvision==0.28.0",
    "transformers==5.12.1",
    "tokenizers==0.22.2",
    "safetensors==0.8.0",
    "huggingface-hub==1.25.1",
    "numpy==2.5.1",
    "pillow==12.3.0",
    "einops",
    "pytest==9.1.1",
]
OPTIONAL_ARTIFACTS = [
    *(f"artifacts/{run}/seed{seed}/projector.pt" for run in ("m1", "m1b") for seed in (0, 1, 2)),
    "artifacts/k26_vision_7eb5002f.safetensors",
]

# The Phase 7 smoke split (tools/m2a_smoke_split.py): 32 conversations and their images.
OPTIONAL_DIRS = ["artifacts/m2a_smoke"]

app = modal.App("sightline-tool")


def _image() -> modal.Image:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*PACKAGES, extra_index_url="https://download.pytorch.org/whl/cu130")
        .add_local_dir(ROOT / "src", "/root/src")
        .add_local_dir(ROOT / "tests", "/root/tests")
        .add_local_dir(ROOT / "configs", "/root/configs")
        .add_local_file(ROOT / "pyproject.toml", "/root/pyproject.toml")
        .add_local_file(
            ROOT / "artifacts/k3_vision_f831ab66.safetensors",
            "/root/artifacts/k3_vision_f831ab66.safetensors",
        )
    )
    for relative in OPTIONAL_ARTIFACTS:
        if (ROOT / relative).exists():
            image = image.add_local_file(ROOT / relative, f"/root/{relative}")
    for relative in OPTIONAL_DIRS:
        if (ROOT / relative).is_dir():
            image = image.add_local_dir(ROOT / relative, f"/root/{relative}")
    return image


@app.function(image=_image(), gpu="A10G", cpu=4.0, memory=16384, timeout=21600)
def run(tool: str, source: str, args: list[str]) -> dict:
    import io
    import os
    import types
    from contextlib import redirect_stdout

    sys.path[:0] = ["/root/src", "/root"]
    os.chdir("/root")
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        if tool == "pytest":
            import pytest

            code = int(pytest.main(args))
        else:
            module = types.ModuleType(tool)
            module.__file__ = f"/root/{tool}.py"
            sys.modules[tool] = module
            exec(compile(source, module.__file__, "exec"), module.__dict__)
            sys.argv = [f"{tool}.py", *args]
            code = module.main()
    written = {
        str(path.relative_to("/root")): path.read_bytes()
        for path in Path("/root/experiments").rglob("*")
        if path.is_file()
    }
    return {"exit_code": code, "stdout": buffer.getvalue(), "experiments": written}


def save_experiments(files: dict[str, bytes]) -> None:
    for relative, data in sorted(files.items()):
        target = ROOT / relative
        if target.exists():
            print(f"fetch: kept existing {relative}", file=sys.stderr)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(f"fetch: wrote {relative}", file=sys.stderr)


def main() -> int:
    argv = sys.argv[1:]
    fetch = argv[:1] == ["--fetch"]
    argv = argv[1:] if fetch else argv
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not argv:
        raise SystemExit("usage: python3 modal/run_tool.py [--fetch] -- <tool|pytest> [args...]")
    tool, args = argv[0], argv[1:]
    path = ROOT / "tools" / f"{tool}.py"
    if tool != "pytest" and not path.exists():
        raise SystemExit(f"unknown tool {tool!r}: no {path}")
    source = "" if tool == "pytest" else path.read_text()
    with app.run():
        result = run.remote(tool, source, args)
    print(result["stdout"])
    if fetch:
        save_experiments(result["experiments"])
    print(json.dumps({"exit_code": result["exit_code"]}))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
