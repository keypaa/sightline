"""Reversible speed switches for the frozen reader.

Each switch changes how a computation runs, never what it computes. Every switch
is measured on its own against the baseline: step time from the probe, and the
gradient gate in DECISIONS/0058.
"""

from __future__ import annotations

import contextlib
import types

import torch
import torch.nn.functional as F
from torch import nn


def _fused_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    # Same steps as Qwen3RMSNorm (normalise in fp32, cast back, then scale by the
    # weight), with the normalisation done by one fused kernel.
    # Autocast is off inside the norm so the fused kernel runs in fp32, as the
    # reference does; under bf16 autocast it would otherwise be free to downcast.
    input_dtype = hidden_states.dtype
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        normed = F.rms_norm(
            hidden_states.to(torch.float32), (hidden_states.shape[-1],), eps=self.variance_epsilon
        )
    return self.weight * normed.to(input_dtype)


def _is_rmsnorm(module: nn.Module) -> bool:
    return type(module).__name__.endswith("RMSNorm") and hasattr(module, "variance_epsilon")


def _set_fused_rmsnorm(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if not _is_rmsnorm(module):
            continue
        if enabled:
            module.forward = types.MethodType(_fused_rmsnorm_forward, module)
        elif "forward" in module.__dict__:
            del module.forward


COMPILE_BACKEND = "inductor"


def _set_compile_reader(model: nn.Module, enabled: bool) -> None:
    # Fuses the reader's elementwise and normalisation kernels. Shapes are static
    # (three sequence lengths in M1), so dynamic=False compiles once per length.
    if enabled:
        if "forward" not in model.__dict__:
            model.forward = torch.compile(model.forward, backend=COMPILE_BACKEND, dynamic=False)
    elif "forward" in model.__dict__:
        del model.forward


SPEED_SWITCHES = {
    "fused_rmsnorm": _set_fused_rmsnorm,
    "compile_reader": _set_compile_reader,
}


def apply_speed(model: nn.Module, enabled: set[str]) -> None:
    """Turn on exactly the named switches and turn every other one off."""

    unknown = set(enabled) - set(SPEED_SWITCHES)
    if unknown:
        raise ValueError(f"unknown speed switches: {sorted(unknown)}")
    for name, setter in SPEED_SWITCHES.items():
        setter(model, name in enabled)


@contextlib.contextmanager
def eager(model: nn.Module):
    """Run the reader without any speed switch, then restore the same switch objects.

    Evaluation generates token by token, so a compiled forward would recompile at
    every cache length. Restoring the saved objects keeps the training compile cache.
    """

    saved = {m: m.__dict__.pop("forward") for m in model.modules() if "forward" in m.__dict__}
    try:
        yield
    finally:
        for module, forward in saved.items():
            module.forward = forward
