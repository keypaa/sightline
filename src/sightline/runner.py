"""Run modes over one loaded session: train, resume, eval, probe, sweep, precision.

``Session.load`` builds everything a mode needs from the config: the frozen reader
(hashed, speed switches applied), the frozen tower, the dataset and its training
batches, encoded once. Every mode writes a run record built from the same config,
so the record states what ran by construction, and ends with the frozen-hash check.
"""

from __future__ import annotations

import json
import random
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import numpy as np
import torch

from sightline import g1
from sightline.config import Config
from sightline.data.batches import build_batches, load_dataset
from sightline.data.coco_captions import caption_session
from sightline.data.conversations import conversation_session
from sightline.freezing import assert_frozen, freeze, parameter_hashes
from sightline.measure import identity_fingerprint, precision_check, profile_one_step
from sightline.progress import ProgressPrinter
from sightline.projector import build_projector, calibrate_output_scale
from sightline.reader import Reader, load_reader
from sightline.record import RunRecord
from sightline.selection import Selection
from sightline.speed import apply_speed, eager
from sightline.train import Trainer
from sightline.vision import VisionTower, load_tower

FIXED_EVAL_SIZE = 64
SUMMARY_WINDOW = 25


def say(text: str) -> None:
    print(text, flush=True)


def set_seeds(seed: int) -> None:
    """Seed every source of randomness: the projector init and the batch order."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def loss_summary(trainer: Trainer, window: int = SUMMARY_WINDOW) -> dict:
    """Loss and gradient norm over the last steps; a norm near zero means no signal."""

    losses = trainer.losses[-window:]
    norms = [float(n) for n in list(trainer.grad_norms)[-window:]]
    return {
        "steps": trainer.step,
        "final_loss": trainer.losses[-1] if trainer.losses else None,
        "mean_loss_last_window": sum(losses) / len(losses) if losses else None,
        "mean_grad_norm": sum(norms) / len(norms) if norms else None,
        "max_grad_norm": max(norms) if norms else None,
        "median_step_s": float(median(trainer.step_times)) if trainer.step_times else None,
    }


def training_data(cfg: Config, reader: Reader, tower: VisionTower, device: str):
    """The dataset and its training batches: conversations from disk, or a benchmark."""

    if cfg.data.name == "m2a_coco":
        return conversation_session(cfg, reader, tower, device)
    if cfg.data.name == "coco_captions":
        # Encoded online, batch by batch: the replication runs the tower live (0096).
        return caption_session(cfg, reader, tower, device)
    dataset = load_dataset(cfg.data.name, cfg.data.seed)
    features = g1.encode(tower, dataset.train)
    batches = build_batches(reader, dataset.train, features, device, cfg.training.micro_batch)
    # The benchmark split is fixed; the order it is presented in varies per seed.
    random.Random(cfg.training.seed).shuffle(batches)
    return dataset, batches


def visual_tokens(batch) -> int | list[int]:
    """The visual-token count, or each row's when they vary (0096)."""

    return list(batch.counts) if batch.counts else int(batch.features.shape[1])


@dataclass
class Session:
    cfg: Config
    reader: Reader
    tower: VisionTower
    dataset: object
    batches: list
    frozen: dict[str, str]
    device: str
    started: float = field(default_factory=time.perf_counter)

    @classmethod
    def load(cls, cfg: Config, device: str = "cuda") -> Session:
        reader = load_reader(cfg.reader, device)
        freeze(reader.model)
        frozen = parameter_hashes(reader.model)
        apply_speed(reader.model, set(cfg.training.speed))
        tower = load_tower(cfg.tower, device)
        dataset, batches = training_data(cfg, reader, tower, device)
        return cls(cfg, reader, tower, dataset, batches, frozen, device)

    @property
    def micro_batches_per_step(self) -> int:
        t = self.cfg.training
        return min(t.global_batch // t.micro_batch, len(self.batches))

    def projector(self) -> torch.nn.Module:
        return build_projector(self.cfg.projector, self.tower.width, self.reader.hidden_size)

    def trainer(self, lr: float | None = None) -> Trainer:
        t = self.cfg.training
        set_seeds(t.seed)
        trainer = Trainer(
            self.reader.model,
            self.projector(),
            self.batches,
            micro_batches_per_step=self.micro_batches_per_step,
            base_lr=t.lr if lr is None else lr,
            warmup_steps=t.warmup_steps,
            max_steps=t.max_steps,
            weight_decay=t.weight_decay,
            betas=t.betas,
            grad_clip=t.grad_clip,
            placeholder_id=self.reader.placeholder_id,
            device=self.device,
            dtype=getattr(torch, t.autocast),
            cycle=True,
            trim_logits=t.trim_logits,
            track_grad_norm=t.track_grad_norm,
            schedule_steps=t.schedule_steps,
            min_lr_ratio=t.min_lr_ratio,
        )
        if self.cfg.projector.calibrate_output_scale:
            scale = calibrate_output_scale(
                trainer.projector, self.reader.embedding, self.batches[0].features
            )
            say(f"output_scale: {scale:.6g}")
        return trainer

    def runtime(self, projector) -> dict:
        """Facts read from the loaded modules, not assumed."""

        return {
            "n_visual_tokens": visual_tokens(self.batches[0]),
            "reader_hidden_size": self.reader.hidden_size,
            "reader_attn": self.reader.model.config._attn_implementation,
            "tower_attn": self.cfg.tower.attn_backend,
            "projector_input_width": projector.input_width,
            "projector_hidden_width": projector.hidden_width,
            "projector_output_width": projector.reader_width,
            "micro_batches_per_step": self.micro_batches_per_step,
            "effective_global_batch": self.micro_batches_per_step * self.cfg.training.micro_batch,
        }

    def record(self, root: Path, outcome: str, projector) -> RunRecord:
        record = RunRecord(root, config=self.cfg, runtime=self.runtime(projector), outcome=outcome)
        record.write()
        return record

    def finish(self, record: RunRecord, event: dict) -> None:
        """Close a mode: GPU hours, the frozen-hash check, and the mode's result event."""

        assert_frozen(self.reader.model, self.frozen)
        record.gpu_hours = round((time.perf_counter() - self.started) / 3600, 4)
        record.write()
        record.append_metric({"event": "frozen_hash", "ok": True, "n_tensors": len(self.frozen)})
        record.append_metric({"seed": self.cfg.training.seed, **event})


# Probe, sweep and precision: measurements that write no checkpoint.


def probe(s: Session) -> dict:
    trainer = s.trainer()
    p = s.cfg.probe
    result = trainer.probe(p.steps, warmup=p.warmup)
    result.update(
        peak_rss_mb=peak_rss_mb(),
        elapsed_s=round(time.perf_counter() - s.started, 2),
        seed=s.cfg.training.seed,
        micro_batch=s.cfg.training.micro_batch,
        trim_logits=s.cfg.training.trim_logits,
        identity=identity_fingerprint(trainer),
    )
    if p.profile:
        # After the timed steps and the fingerprint, so neither is perturbed.
        result["kernels"] = profile_one_step(trainer)
    root = Path("experiments") / s.cfg.run_name / "probe" / f"micro{s.cfg.training.micro_batch}"
    record = s.record(root, f"probe: {p.steps} timed steps", trainer.projector)
    s.finish(record, {"event": "m1b_probe", **result})
    print(json.dumps(result, indent=2))
    return result


def sweep(s: Session) -> list[dict]:
    rows = []
    for lr in s.cfg.training.sweep_lrs:
        trainer = s.trainer(lr)
        trainer.train()
        rows.append({"lr": lr, **loss_summary(trainer)})
        say(json.dumps(rows[-1]))
    root = s.cfg.experiment_dir.parent / "sweep" / f"seed{s.cfg.training.seed}"
    record = s.record(root, f"LR sweep over {len(rows)} values", trainer.projector)
    s.finish(record, {"event": "m1b_lr_sweep", "rows": rows})
    return rows


def precision(s: Session) -> dict:
    trainer = s.trainer()
    p = s.cfg.probe
    result = precision_check(trainer, s.reader.model, p.precision_repeats, set(p.precision_stack))
    result["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    root = s.cfg.experiment_dir.parent / "precision"
    record = s.record(root, "bf16 and speed switches against an fp32 reference", trainer.projector)
    s.finish(record, {"event": "m1_precision_check", **result})
    print(json.dumps(result, indent=2))
    return result


# Train, resume and eval: the M1 path, ending in the G1 evaluation.


@dataclass
class FixedEval:
    """A fixed 64-example training subset, encoded once, scored every N steps."""

    examples: list
    features: torch.Tensor
    prompts: list

    @classmethod
    def build(cls, s: Session) -> FixedEval:
        examples = g1.sample_subset(list(s.dataset.train), FIXED_EVAL_SIZE, seed=0)
        features = g1.encode(s.tower, examples)
        return cls(examples, features, g1.prompts(s.reader, examples, features.shape[1], s.device))


class StepHook:
    """Progress line, step metrics, periodic exact match and checkpoints."""

    def __init__(self, s: Session, trainer: Trainer, record: RunRecord) -> None:
        t = s.cfg.training
        self.s, self.trainer, self.record, self.t = s, trainer, record, t
        self.progress = ProgressPrinter(t.max_steps, t.progress_every, label=f"[seed {t.seed}]")
        self.fixed = FixedEval.build(s) if s.cfg.eval.every > 0 else None
        self.select = (
            Selection.build(s.cfg, s.reader, s.tower, s.dataset, s.device)
            if s.cfg.eval.select_split
            else None
        )
        self.answerer = g1.Answerer(s.reader)
        self.started = time.perf_counter()

    @staticmethod
    def due(step: int, every: int) -> bool:
        return every > 0 and step % every == 0

    def __call__(self, info: dict) -> None:
        step = info["step"]
        self.progress({**info, "elapsed_s": time.perf_counter() - self.started})
        if self.due(step, self.t.log_every):
            self.record.append_metric({"event": "m1b_step", "seed": self.t.seed, **info})
        if self.fixed is not None and self.due(step, self.s.cfg.eval.every):
            self.score(step, info["loss"])
        if self.select is not None and self.due(step, self.s.cfg.eval.every):
            self.choose(step)
        if self.due(step, self.t.save_every) and step != self.t.max_steps:
            self.trainer.save_checkpoint(self.s.cfg.checkpoint)
            say(f"[seed {self.t.seed}]  checkpoint at step {step}/{self.t.max_steps}")

    def score(self, step: int, loss: float) -> None:
        f = self.fixed
        with eager(self.s.reader.model):
            accuracy = g1.exact_match(
                self.answerer, self.trainer.projector, f.examples, f.features, f.prompts
            )
        event = {"event": "m1b_acc", "seed": self.t.seed, "step": step, "accuracy": accuracy}
        self.record.append_metric({**event, "loss": loss})
        say(f"[seed {self.t.seed}]  acc {json.dumps(accuracy)} at step {step}")

    def choose(self, step: int) -> None:
        with eager(self.s.reader.model):
            event = self.select.score(self.answerer, self.trainer.projector, step)
        self.record.append_metric({**event, "seed": self.t.seed})
        mark = "  new best" if event["new_best"] else ""
        say(f"[seed {self.t.seed}]  {event['split']} score {event['score']:.4f} at {step}{mark}")
        if self.select.selector.stop:
            self.trainer.stop = True
            best = self.select.selector.best_step
            say(f"[seed {self.t.seed}]  patience exhausted; best step {best}")


def load_projector_weights(trainer: Trainer, path: Path) -> None:
    """Load a checkpoint's projector for evaluation; old ones predate output scaling."""

    state = torch.load(path, weights_only=False)
    projector_state = state["projector"]
    scaled = "output_scale" in trainer.projector.state_dict()
    old = scaled and "output_scale" not in projector_state
    if old:
        say("warning: checkpoint predates output scaling; loading with output_scale = 1.0")
    trainer.projector.load_state_dict(projector_state, strict=not old)
    trainer.step = state["step"]


def resume_from_checkpoint(s: Session, trainer: Trainer, hook: StepHook) -> None:
    if hook.select is not None:
        raise SystemExit("resume: not supported with eval.select_split (0065); rerun")
    if not s.cfg.checkpoint.exists():
        raise SystemExit(f"resume: no checkpoint at {s.cfg.checkpoint}")
    trainer.load_checkpoint(s.cfg.checkpoint)
    say(f"resumed at step {trainer.step}/{s.cfg.training.max_steps}")


def take_selected(s: Session, trainer: Trainer, record: RunRecord, select: Selection) -> None:
    """Record the selection curve, then put the selected projector in place for G1."""

    summary = {"split": select.split, "trained_steps": trainer.step, **select.selector.summary()}
    record.append_metric({"event": "select_result", "seed": s.cfg.training.seed, **summary})
    load_projector_weights(trainer, s.cfg.best_checkpoint)


def train(s: Session, *, resume: bool = False) -> dict | None:
    trainer = s.trainer()
    record = s.record(s.cfg.experiment_dir, "training + G1 evaluation", trainer.projector)
    if s.cfg.eval.debug_generations:
        # Fail fast: rehearse the diagnostic once before a long run.
        with eager(s.reader.model):
            g1.debug_generations(
                g1.Answerer(s.reader), s.tower, trainer.projector, s.dataset.train, 1
            )
        say("diagnostic self-check ok")
    trainer.on_step = hook = StepHook(s, trainer, record)
    if resume:
        resume_from_checkpoint(s, trainer, hook)
    trainer.train()
    trainer.save_checkpoint(s.cfg.checkpoint)
    if hook.select is not None:
        take_selected(s, trainer, record, hook.select)
    return after_training(s, trainer, record)


def evaluate(s: Session) -> dict | None:
    trainer = s.trainer()
    load_projector_weights(trainer, s.cfg.evaluated_checkpoint)
    # Its own directory, so the training record survives (0062 NOTES).
    record = s.record(s.cfg.experiment_dir / "eval", "G1 evaluation only", trainer.projector)
    return after_training(s, trainer, record)


def after_training(s: Session, trainer: Trainer, record: RunRecord) -> dict | None:
    """Evaluation always runs the plain reader: speed switches are for training only."""

    with eager(s.reader.model):
        return _after_training(s, trainer, record)


def _after_training(s: Session, trainer: Trainer, record: RunRecord) -> dict | None:
    e = s.cfg.eval
    if not (e.after_train or e.debug_generations):
        # Loss only: M2a has no evaluation split until Phase 8.
        summary = loss_summary(trainer)
        s.finish(record, {"event": "m1b_train", **summary})
        print(json.dumps(summary, indent=2))
        return summary
    split = g1.sample_subset(list(getattr(s.dataset, e.split)), e.limit)
    answerer = g1.Answerer(s.reader)
    if e.debug_generations:
        for line in g1.debug_generations(
            answerer, s.tower, trainer.projector, split, e.debug_generations
        ):
            print(line)
        return None
    return run_g1(s, trainer, record, answerer, split)


def run_g1(s: Session, trainer: Trainer, record: RunRecord, answerer, split) -> dict:
    # The untrained control is the next projector drawn from the seeded stream.
    untrained = s.projector().to(s.device)
    result = g1.run_g1(
        answerer,
        s.tower,
        (trainer.projector, untrained),
        split,
        canvas=s.cfg.tower.canvas,
        seed=s.cfg.training.seed,
    )
    seed, e = s.cfg.training.seed, s.cfg.eval
    summary = {
        "seed": seed,
        "steps": trainer.step,
        "eval_split": e.split,
        "eval_limit": e.limit,
        "final_loss": trainer.losses[-1] if trainer.losses else None,
        "loss_every_100": trainer.losses[::100],
        "elapsed_s": round(time.perf_counter() - s.started, 2),
        "peak_rss_mb": peak_rss_mb(),
        "max_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "g1_pass": result["g1_pass"],
    }
    record.append_metric({"event": "g1_raw", "seed": seed, "per_task": result["per_task"]})
    s.finish(
        record,
        {
            "event": "g1",
            "g1_pass": result["g1_pass"],
            "eval_split": e.split,
            "parser": "exact",
            "answer_breakdown": result["answer_breakdown"],
            "report": result["report"],
        },
    )
    keys = ("report", "g1_pass", "answer_breakdown")
    print(json.dumps({**summary, "eval": {k: result[k] for k in keys}}, indent=2))
    return result


MODES = {
    "train": train,
    "resume": lambda s: train(s, resume=True),
    "eval": evaluate,
    "probe": probe,
    "sweep": sweep,
    "precision": precision,
}
