"""Token-alignment init for a projector retargeted to a new reader (DECISIONS/0096).

The paper's Eq. 4: the source projector (Kimi's own ``mm_projector``) was trained
for Kimi's text model. Fit an affine map from Kimi's token embeddings to the target
reader's over the tokens both vocabularies share, by least squares with an
intercept, and fold it into the source projector's output layer. No new parameter.
Every step mirrors the owner's snapshot (``scripts/shared_vocab.py``,
``scripts/build_projector.py``) so the fit statistics can be compared exactly.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import torch

SOURCE_PREFIX = "mm_projector."
# Kimi's PatchMergerMLP names -> the KimiProjector's.
NAMES = {"pre_norm": "pre_norm", "proj.0": "fc1"}


@dataclass(frozen=True)
class Fit:
    weight: torch.Tensor  # (target, source)
    bias: torch.Tensor  # (target,)
    relative_mse: float
    mean_cosine: float


def parse_tiktoken(text: str) -> dict[bytes, int]:
    """A ``tiktoken.model`` file: one ``base64-token rank`` per line, in file order."""

    ranks = {}
    for line in text.splitlines():
        if line.strip():
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    return ranks


def byte_surface() -> dict[int, str]:
    """Byte -> the printable character byte-level BPE vocabularies use for it."""

    from transformers.convert_slow_tokenizer import bytes_to_unicode

    return bytes_to_unicode()


def shared_vocab(
    ranks: dict[bytes, int], target_vocab: dict[str, int], b2u: dict[int, str]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Source and target ids of every token both vocabularies hold, sorted by surface form."""

    source = {}
    for raw, rank in ranks.items():
        source.setdefault("".join(b2u[b] for b in raw), rank)
    shared = sorted(set(source) & set(target_vocab))
    return (
        torch.tensor([source[s] for s in shared], dtype=torch.long),
        torch.tensor([target_vocab[s] for s in shared], dtype=torch.long),
    )


def fit_affine(source: torch.Tensor, target: torch.Tensor, ridge: float = 1e-6) -> Fit:
    """Least squares ``target ~ W source + c`` via the normal equations, in fp32."""

    x = torch.cat([source.float(), torch.ones(len(source), 1, device=source.device)], dim=1)
    y = target.float()
    xtx = x.T @ x
    solution = torch.linalg.solve(xtx + ridge * torch.eye(xtx.shape[0], device=x.device), x.T @ y)
    with torch.no_grad():
        predicted = x @ solution
        relative_mse = float(((predicted - y) ** 2).sum() / (y**2).sum())
        cosine = float(torch.nn.functional.cosine_similarity(predicted, y, dim=-1).mean())
    return Fit(solution[:-1].T.contiguous(), solution[-1].contiguous(), relative_mse, cosine)


def fold(fit: Fit, weight: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``W (W_out z + b_out) + c`` as one linear layer: ``(W W_out, W b_out + c)``."""

    w = fit.weight.to(weight.device)
    return w @ weight.float(), w @ bias.float() + fit.bias.to(weight.device)


def init_state(kimi: dict[str, torch.Tensor], fit: Fit) -> dict[str, torch.Tensor]:
    """The KimiProjector's state: Kimi's norm and first layer, the folded output layer."""

    state = {}
    for source, name in NAMES.items():
        for p in ("weight", "bias"):
            state[f"{name}.{p}"] = kimi[f"{SOURCE_PREFIX}{source}.{p}"].float()
    weight, bias = fold(
        fit, kimi[f"{SOURCE_PREFIX}proj.2.weight"], kimi[f"{SOURCE_PREFIX}proj.2.bias"]
    )
    state["fc2.weight"], state["fc2.bias"] = weight.cpu(), bias.cpu()
    return state


# Gate 1 of 0096: the snapshot's fit, Kimi -> this reader only (0100 records others ungated).
GATED_TARGET = "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
GATE_ONE = {"shared": 95367, "mse": (0.77, 0.89, 0.7814), "cosine": (0.36, 0.50, 0.4633)}
GATE_TOL = 0.01


def _within(value: float, bounds: tuple[float, float, float]) -> bool:
    lo, hi, ref = bounds
    return lo <= value <= hi and abs(value - ref) <= GATE_TOL


def gate_one(target: str, n_shared: int, fit: Fit) -> dict[str, bool] | None:
    """Gate 1's checks for the replicated pair; None for any other target reader."""

    if target != GATED_TARGET:
        return None
    return {
        "shared_tokens": n_shared == GATE_ONE["shared"],
        "relative_mse": _within(fit.relative_mse, GATE_ONE["mse"]),
        "mean_cosine": _within(fit.mean_cosine, GATE_ONE["cosine"]),
    }
