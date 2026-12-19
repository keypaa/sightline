"""Answer-only objective.

Cross-entropy over supervised answer tokens; positions with label ``-100`` are
ignored. A prompt-only sample has no supervised positions and contributes a
zero loss (with a gradient path, so ``backward`` is still valid).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def answer_only_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if labels.numel() == 0 or (labels != IGNORE_INDEX).sum() == 0:
        return logits.sum() * 0.0
    # fp32 whatever the logits' dtype, as HF's labels loss (DECISIONS/0099).
    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def supervised_span(labels: torch.Tensor) -> int:
    """Positions from each row's first supervised label to the end; the max over rows.

    Logit trimming keeps this many positions (plus one). For an M1 row, whose answer
    ends the row, it equals the number of supervised tokens. A multi-turn row also
    supervises earlier turns (DECISIONS/0071), and they must stay inside the kept span.
    """

    supervised = labels != IGNORE_INDEX
    if not bool(supervised.any()):
        return 0
    first = supervised.float().argmax(dim=1)
    has_any = supervised.any(dim=1)
    return int(((labels.shape[1] - first) * has_any).max())
