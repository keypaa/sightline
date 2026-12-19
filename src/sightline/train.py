"""Training loop, checkpoints and resume.

Only the projector trains. The loop uses gradient accumulation, answer-only
cross-entropy, AdamW, a warmup-then-cosine schedule, gradient clipping and
bf16 autocast on CUDA. Checkpoints hold the projector, optimizer, scheduler,
step and RNG states so a run can resume exactly.
"""

from __future__ import annotations

import random
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch

from sightline.backbone import splice, splice_ragged
from sightline.objective import answer_only_loss, supervised_span
from sightline.scheduler import warmup_cosine_lr

# Marks checkpoints written after the squared-LR fix (DECISIONS/0055).
LR_SCHEDULE = "multiplier"


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor
    features: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor | None = None
    n_supervised: int | None = None
    # Per-row visual-token counts when they vary (0096); features are then (sum, width).
    counts: tuple[int, ...] | None = None


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        projector: torch.nn.Module,
        batches: list[Batch],
        *,
        micro_batches_per_step: int,
        base_lr: float,
        warmup_steps: int,
        max_steps: int,
        weight_decay: float,
        betas: tuple[float, float],
        grad_clip: float,
        placeholder_id: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        cycle: bool = False,
        trim_logits: bool = True,
        track_grad_norm: bool = False,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        schedule_steps: int | None = None,
        min_lr_ratio: float = 0.0,
    ) -> None:
        self.model = model
        self.projector = projector
        self.batches = batches
        self.micro_batches_per_step = micro_batches_per_step
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.grad_clip = grad_clip
        self.placeholder_id = placeholder_id
        self.device = torch.device(device)
        self.dtype = dtype
        self.cycle = cycle
        self.trim_logits = trim_logits
        self.track_grad_norm = track_grad_norm
        self.on_step = on_step
        # Set by a step hook to end training early (checkpoint selection, 0065).
        self.stop = False
        self.step_times: deque[float] = deque(maxlen=50)
        self.grad_norms: deque = deque(maxlen=50)
        self.projector = projector.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.projector.parameters(),
            lr=base_lr,
            betas=betas,
            weight_decay=weight_decay,
        )
        # LambdaLR multiplies the optimizer's base LR by the lambda, so the lambda
        # is the schedule's multiplier (base 1.0). Passing base_lr here squared the
        # LR (DECISIONS/0055). The cosine runs over ``schedule_steps`` (default
        # max_steps) down to ``min_lr_ratio`` (0096: 5,000 steps, 10 %, stopped early).
        horizon = max_steps if schedule_steps is None else schedule_steps
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: warmup_cosine_lr(step, horizon, warmup_steps, 1.0, min_lr_ratio),
        )
        self.step = 0
        self.losses: list[float] = []

    def _indices(self, step: int) -> list[int]:
        start = step * self.micro_batches_per_step
        if self.cycle:
            start = start % len(self.batches)
            return [(start + i) % len(self.batches) for i in range(self.micro_batches_per_step)]
        return list(range(start, start + self.micro_batches_per_step))

    def _accumulate(self, indices: list[int]) -> float:
        """Forward and backward over one optimizer step's micro-batches; returns the loss."""

        total_loss = 0.0
        autocast_enabled = self.dtype == torch.bfloat16 and self.device.type == "cuda"
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=autocast_enabled
        ):
            for idx in indices:
                batch = self.batches[idx]
                input_ids = batch.input_ids.to(self.device)
                features = batch.features.to(self.device)
                labels = batch.labels.to(self.device)
                spliced = self._splice(batch, input_ids, self.projector(features))
                logits = self._logits(spliced, batch.attention_mask, labels, batch.n_supervised)
                loss = answer_only_loss(
                    logits[:, :-1], labels[:, labels.shape[1] - (logits.shape[1] - 1) :]
                )
                (loss / self.micro_batches_per_step).backward()
                total_loss += loss.item() / self.micro_batches_per_step
        return total_loss

    def _splice(self, batch: Batch, input_ids: torch.Tensor, visual: torch.Tensor):
        weight = self.model.get_input_embeddings().weight
        if batch.counts is None:
            return splice(input_ids, visual, self.placeholder_id, weight)
        return splice_ragged(input_ids, visual, batch.counts, self.placeholder_id, weight)

    def loss_and_grad(self, step: int = 0) -> tuple[float, torch.Tensor]:
        """Loss and flattened, unclipped projector gradient for ``step``'s micro-batches.

        Uses the train step's own code path and changes no state: no optimizer or
        scheduler step, gradients zeroed afterwards. Speed changes are compared on
        this gradient (DECISIONS/0058).
        """

        self.model.eval()
        self.projector.train()
        self.optimizer.zero_grad()
        loss = self._accumulate(self._indices(step))
        grad = torch.cat(
            [p.grad.reshape(-1) for p in self.projector.parameters() if p.grad is not None]
        ).clone()
        self.optimizer.zero_grad()
        return loss, grad

    def train_step(self) -> None:
        started = time.perf_counter()
        self.model.eval()
        self.projector.train()
        self.optimizer.zero_grad()
        total_loss = self._accumulate(self._indices(self.step))

        grad_norm = torch.nn.utils.clip_grad_norm_(self.projector.parameters(), self.grad_clip)
        self.grad_norms.append(grad_norm.detach())
        # The LR this update uses; the scheduler moves it on right after.
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        self.losses.append(total_loss)
        self.step += 1
        self.step_times.append(time.perf_counter() - started)
        if self.on_step is not None:
            self.on_step(
                {
                    "step": self.step,
                    "loss": total_loss,
                    "lr": lr,
                    "step_s": self.step_times[-1],
                    "median_step_s": float(median(self.step_times)),
                    "grad_norm": self.recent_grad_norm()
                    if self.track_grad_norm and self.grad_norms
                    else None,
                    "step_times": len(self.step_times),
                }
            )

    def train(self, max_steps: int | None = None) -> list[float]:
        if max_steps is None:
            max_steps = self.max_steps
        while self.step < max_steps and not self.stop:
            self.train_step()
        return self.losses

    def _logits(
        self,
        spliced: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor,
        n_supervised: int | None = None,
    ) -> torch.Tensor:
        """Reader logits, trimmed to the positions that can be supervised.

        Only the answer tokens carry a label, so projecting the vocabulary at
        every position costs a [batch, seq, vocab] tensor for nothing. With
        ``logits_to_keep`` the reader computes the last k+1 positions, where k is
        the span from the first supervised token to the end of the row
        (``supervised_span``): every supervised target is predicted from there.

        ``n_supervised`` is passed in from the batch, which was built on the
        host, so the common path never reads a device tensor and never syncs.
        Reading it off the labels is only a fallback for callers that build
        batches themselves.
        """

        keep = 0
        if self.trim_logits:
            if n_supervised is None:
                n_supervised = supervised_span(labels)
            if n_supervised:
                keep = min(n_supervised + 1, labels.shape[1])
        return self.model(
            inputs_embeds=spliced, attention_mask=attention_mask, logits_to_keep=keep
        ).logits

    def probe(self, steps: int, warmup: int = 2) -> dict[str, Any]:
        """Time ``steps`` optimizer steps after ``warmup`` untimed ones.

        Used to record a baseline before an optimization (project rule 9):
        the warmup steps absorb cudnn autotuning and allocator growth, so the
        reported ``step_s`` is steady-state. No checkpoint is written; the
        caller discards the probe run.
        """

        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}")
        if warmup:
            self.train(max_steps=self.step + warmup)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        first = len(self.losses)
        started = time.perf_counter()
        self.train(max_steps=self.step + steps)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        return {
            "steps": steps,
            "warmup": warmup,
            "step_s": round(elapsed / steps, 4),
            "median_step_s": round(float(median(list(self.step_times)[-steps:])), 4),
            "max_step_s": round(max(list(self.step_times)[-steps:]), 4),
            "loss_first": self.losses[first],
            "loss_last": self.losses[-1],
            "peak_gpu_memory_mb": round(
                torch.cuda.max_memory_allocated(self.device) / 1024 / 1024, 1
            )
            if self.device.type == "cuda"
            else None,
        }

    def recent_grad_norm(self) -> float:
        """Last gradient norm, read from the device on demand.

        Reading it costs a device sync, so callers that only want speed keep
        ``track_grad_norm`` off; the norm is still accumulated for anyone who
        asks later.
        """

        return float(self.grad_norms[-1]) if self.grad_norms else float("nan")

    def state_dict(self) -> dict[str, Any]:
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        return {
            "projector": self.projector.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "step": self.step,
            "lr_schedule": LR_SCHEDULE,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": cuda_rng,
                "numpy": np.random.get_state(),
                "random": random.getstate(),
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("lr_schedule") != LR_SCHEDULE:
            raise ValueError(
                "checkpoint has no lr_schedule marker: it was written with the squared-LR "
                "schedule (DECISIONS/0055) and cannot be resumed; start a fresh run"
            )
        self.projector.load_state_dict(state["projector"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step = state["step"]

        rng = state.get("rng") if isinstance(state, dict) else None
        if rng is not None:
            torch.set_rng_state(rng["torch"])
            if rng["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng["cuda"])
            np.random.set_state(rng["numpy"])
            random.setstate(rng["random"])

    def save_checkpoint(self, path: str | Path) -> None:
        """Write a checkpoint atomically.

        The state goes to a temporary file first and is then renamed, so an
        interrupted save cannot leave a half-written checkpoint behind. This is
        what makes periodic checkpointing safe to run during training.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)

    def load_checkpoint(self, path: str | Path) -> None:
        self.load_state_dict(torch.load(path, weights_only=False))
