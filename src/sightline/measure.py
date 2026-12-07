"""Measurements behind the speed decisions (DECISIONS/0058).

- ``precision_check``: how far bf16, and bf16 with each speed switch, sit from an
  fp32 gradient on the same step; ``fp32_gate`` is the adopted acceptance rule.
- ``identity_fingerprint``: exact losses and the projector's bytes, for bitwise
  comparison of two runs.
- ``profile_one_step``: GPU kernel time for one step, by category.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib

import torch

from sightline.speed import SPEED_SWITCHES, apply_speed

# Adopted by the owner on 2026-12-07 (DECISIONS/0058).
FP32_GATE_GRAD_FACTOR = 1.10
FP32_GATE_LOSS_REL = 5e-3


def fp32_gate(
    *, baseline_grad: list[float], candidate_grad: list[float], candidate_loss_rel: float
) -> dict:
    """A switch may not sit further from fp32 than bf16 already does (plus 10%)."""

    verdict = {
        "grad": max(candidate_grad) <= FP32_GATE_GRAD_FACTOR * max(baseline_grad),
        "loss": candidate_loss_rel <= FP32_GATE_LOSS_REL,
    }
    verdict["pass"] = all(verdict.values())
    return verdict


def _buffers(model: torch.nn.Module):
    for module in model.modules():
        for name, buf in module._buffers.items():
            if buf is not None:
                yield module, name, buf


@contextlib.contextmanager
def fp32_reference(trainer, model: torch.nn.Module):
    """Run step 0 with the reader, projector inputs and maths in fp32, then restore.

    bf16 -> fp32 -> bf16 is lossless, so every weight comes back bit for bit; the
    caller's frozen-hash check confirms it.
    """

    dtypes = {name: t.dtype for name, t in model.named_parameters()}
    buffer_dtypes = {(id(m), name): buf.dtype for m, name, buf in _buffers(model)}
    saved = {i: trainer.batches[i] for i in trainer._indices(0)}
    saved_dtype = trainer.dtype
    for i, batch in saved.items():
        trainer.batches[i] = dataclasses.replace(batch, features=batch.features.float())
    model.float()
    trainer.dtype = torch.float32
    try:
        yield
    finally:
        trainer.dtype = saved_dtype
        for i, batch in saved.items():
            trainer.batches[i] = batch
        for name, param in model.named_parameters():
            param.data = param.data.to(dtypes[name])
        for module, name, buf in list(_buffers(model)):
            module._buffers[name] = buf.to(buffer_dtypes[(id(module), name)])


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def _variant(trainer, model, switches: set[str], repeats: int, ref_loss, ref_grad) -> dict:
    apply_speed(model, switches)
    runs = [trainer.loss_and_grad(step=0) for _ in range(repeats)]
    return {
        "loss": [r[0] for r in runs],
        "loss_rel_vs_fp32": max(abs(r[0] - ref_loss) / abs(ref_loss) for r in runs),
        "grad_rel_vs_fp32": [_rel(r[1], ref_grad) for r in runs],
    }


def precision_check(trainer, model, repeats: int, stack: set[str] | None = None) -> dict:
    """Distance of bf16 and of each speed switch from an fp32 reference gradient."""

    with fp32_reference(trainer, model):
        reference = [trainer.loss_and_grad(step=0) for _ in range(repeats)]
    ref_loss, ref_grad = reference[0]
    variants = [("bf16", set())] + [(k, {k}) for k in sorted(SPEED_SWITCHES)]
    if stack:
        variants.append(("+".join(sorted(stack)), set(stack)))
    results = {
        name: _variant(trainer, model, switches, repeats, ref_loss, ref_grad)
        for name, switches in variants
    }
    apply_speed(model, set())
    base = results["bf16"]["grad_rel_vs_fp32"]
    for name in results.keys() - {"bf16"}:
        variant = results[name]
        variant["gate"] = fp32_gate(
            baseline_grad=base,
            candidate_grad=variant["grad_rel_vs_fp32"],
            candidate_loss_rel=variant["loss_rel_vs_fp32"],
        )
    return {
        "repeats": repeats,
        "fp32_loss": ref_loss,
        "fp32_self_rel": max((_rel(g, ref_grad) for _, g in reference[1:]), default=0.0),
        "variants": results,
    }


def identity_fingerprint(trainer) -> dict:
    """Exact losses and a hash of the projector's bytes, for bitwise run comparison."""

    digest = hashlib.sha256()
    for name, tensor in sorted(trainer.projector.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return {"losses": [float(x) for x in trainer.losses], "projector_sha256": digest.hexdigest()}


KERNEL_CATEGORIES = (
    ("matmul", ("gemm", "cutlass", "xmma", "cublas", "matmul")),
    ("attention", ("flash", "fmha", "attention", "attn")),
    ("memory", ("memcpy", "memset")),
)


def kernel_category(name: str) -> str:
    lowered = name.lower()
    for category, keys in KERNEL_CATEGORIES:
        if any(k in lowered for k in keys):
            return category
    return "other"


def _cuda_rows(prof) -> list[tuple[float, int, str]]:
    from torch.autograd import DeviceType

    rows = []
    for event in prof.key_averages():
        total_us = float(getattr(event, "device_time_total", 0.0) or 0.0)
        if event.device_type == DeviceType.CUDA and total_us > 0:
            rows.append((total_us / 1e3, event.count, event.key))
    return sorted(rows, reverse=True)


def profile_one_step(trainer) -> dict:
    """GPU kernel time for one training step, by category and top kernels."""

    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        trainer.train(max_steps=trainer.step + 1)
        torch.cuda.synchronize()
    rows = _cuda_rows(prof)
    categories: dict[str, float] = {}
    for ms, _, name in rows:
        category = kernel_category(name)
        categories[category] = categories.get(category, 0.0) + ms
    return {
        "gpu_ms_total": round(sum(r[0] for r in rows), 1),
        "by_category_ms": {k: round(v, 1) for k, v in sorted(categories.items())},
        "top": [[round(ms, 1), count, name[:120]] for ms, count, name in rows[:25]],
    }
