#!/usr/bin/env python3
"""Run the M1 training and G1 evaluation on the local GPU.

Usage:
    python tools/run_m1.py --seed 0 --max-steps 2048 --micro-batch 16
    python tools/run_m1.py --seed 0 --probe-steps 20 --micro-batch 16
    python tools/run_m1.py --seed 0 --resume
    python tools/run_m1.py --seed 0 --eval-only

A progress line (step, percentage, loss, median step time, elapsed, ETA) is
printed every --progress-every steps. --resume continues from the checkpoint on
disk, so an interrupted run picks up where it stopped; the checkpoint holds the
projector, optimizer, scheduler, step and RNG states.

Settings are the Baseten reference: global batch 128, AdamW (0.9, 0.95),
weight decay 0.1, LR 3e-4, warmup 50, 2048 steps, bf16 autocast, fp32
projector and optimizer state.

Outputs:
    experiments/m1b_train/seed<seed>/run.json
    experiments/m1b_train/seed<seed>/metrics.jsonl
    artifacts/m1b/seed<seed>/projector.pt
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import random
import resource
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from sightline.backbone import splice
from sightline.config import Config, resolve_config
from sightline.data.m1_synthetic import generate_m1_dataset
from sightline.evaluate import first_line_answer, g1_pass, g1_report, normalise_answer
from sightline.freezing import assert_frozen, freeze, parameter_hashes
from sightline.generate import generate_new_tokens
from sightline.progress import ProgressPrinter
from sightline.projector import Projector, calibrate_output_scale
from sightline.record import RunRecord
from sightline.speed import SPEED_SWITCHES, apply_speed
from sightline.train import Batch, Trainer
from sightline.vision_k3_encoder import K3VisionEncoder

QWEN3_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
IMAGE_PAD = 151655
# Fixed trainer hyper-parameters, shared by the trainer and the run record so the
# record cannot drift from what ran.
TRAIN_HPARAMS = {
    "warmup_steps": 50,
    "weight_decay": 0.1,
    "betas": (0.9, 0.95),
    "grad_clip": 1.0,
    "target_global_batch": 128,
}
MODEL_ROOT = Path("artifacts/models/Qwen3-1.7B")
K3_WEIGHTS = Path("artifacts/k3_vision_f831ab66.safetensors")
CHAT_TEMPLATE = {
    "tokenizer_sha256": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "rendered_sha256": "1d91a8fec65d03716b986d047a50d68711028dd97f742f687ef69bee7379c454",
    "enable_thinking": False,
}


@dataclass(frozen=True)
class VisualSpec:
    """How K3 features are presented to the reader.

    The shipped design uses all 256 merged patches. The single-token mode is a
    test-only ablation (DECISIONS 0036): it mean-pools the same features into one
    vector, exactly as the linear probe did. Nothing here is hard-coded in the
    prompt or the splice; every consumer derives its placeholder count from spec.
    """

    n_tokens: int
    pooling: str  # "patches" or "mean"

    @property
    def placeholder(self) -> str:
        return "<|image_pad|>" * self.n_tokens

    def prepare(self, features: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return features.float().mean(dim=1).unsqueeze(1).to(features.dtype)
        if self.pooling == "patches":
            return features
        raise ValueError(f"unknown visual pooling {self.pooling!r}")


VISUAL_SPECS = {
    256: VisualSpec(256, "patches"),
    1: VisualSpec(1, "mean"),
}


def load_reader():
    if (MODEL_ROOT / "config.json").exists():
        tok = AutoTokenizer.from_pretrained(str(MODEL_ROOT))
        model = AutoModelForCausalLM.from_pretrained(str(MODEL_ROOT), dtype=torch.bfloat16)
    else:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision=QWEN3_REVISION)
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-1.7B", revision=QWEN3_REVISION, dtype=torch.bfloat16
        )
    return tok, model.eval()


def build_batches(examples, features, tok, device, micro_batch, spec: VisualSpec):
    singles = []
    for i, example in enumerate(examples):
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": spec.placeholder + example.question}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        prompt_ids = tok(prompt_text, return_tensors="pt")["input_ids"].to(device)
        answer_ids = tok(
            example.answer + tok.eos_token,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(device)
        train_ids = torch.cat([prompt_ids, answer_ids], dim=1)
        labels = torch.full_like(train_ids, -100)
        labels[:, prompt_ids.shape[1] :] = answer_ids
        singles.append(Batch(train_ids, features[i : i + 1], labels))

    def merge(part):
        input_ids = torch.cat([b.input_ids for b in part], dim=0)
        features = torch.cat([b.features for b in part], dim=0)
        labels = torch.cat([b.labels for b in part], dim=0)
        return Batch(
            input_ids,
            features,
            labels,
            n_supervised=int((labels != -100).sum(dim=1).max()) if len(labels) else 0,
        )

    return [merge(singles[i : i + micro_batch]) for i in range(0, len(singles), micro_batch)]


def answer_parser(name: str) -> Callable[[str], str]:
    """Return the answer normaliser named by ``--parser``.

    ``exact`` is the frozen G1 rule and stays the default. ``first-line`` is the
    diagnostic that scores an answer followed by trailing markdown.
    """

    parsers = {"exact": normalise_answer, "first-line": first_line_answer}
    if name not in parsers:
        raise ValueError(f"unknown parser {name!r}; choose from {sorted(parsers)}")
    return parsers[name]


def generate_answer(model, tok, projector, prompt_ids, features, device, parser=normalise_answer):
    with torch.no_grad():
        visual = projector(features.float())
        inputs_embeds = splice(prompt_ids, visual, IMAGE_PAD, model.get_input_embeddings().weight)
        generated = generate_new_tokens(
            model,
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=8,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    return parser(tok.decode(generated[0], skip_special_tokens=True))


def sample_subset(items: list, n: int | None, seed: int = 0) -> list:
    """Take n items at random, deterministically.

    The M1 splits are ordered by answer, so ``items[:n]`` is a biased sample and
    a fixed stride can alias onto one class when the stride matches the ordering
    period. A seeded shuffle is unbiased and reproducible.
    """

    if n is None or n >= len(items):
        return list(items)
    return random.Random(seed).sample(list(items), n)


def set_seeds(seed: int) -> None:
    """Seed every source of randomness the runner uses.

    ``--seed`` has to reach the projector initialisation and the batch order, or
    three "seeds" are the same run repeated and differ only by GPU
    nondeterminism. The dataset stays at seed 0: the benchmark split is fixed,
    what varies per seed is the initialisation and the order of presentation.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_fixed_eval(tok, encoder, examples, device, spec: VisualSpec, n: int = 64):
    """A fixed evaluation subset: prompts and features encoded once."""

    examples = sample_subset(list(examples), n, seed=0)
    features = spec.prepare(torch.cat([encoder.encode([e.image]) for e in examples], dim=0))
    prompts = [build_prompt(tok, example, device, spec) for example in examples]
    return examples, features, prompts


def exact_match(model, tok, projector, examples, features, prompts, device, parser) -> dict:
    """Greedy exact match per task over a fixed subset."""

    hits: dict[str, list[bool]] = {}
    for i, example in enumerate(examples):
        got = generate_answer(
            model, tok, projector, prompts[i], features[i : i + 1], device, parser
        )
        hits.setdefault(example.task, []).append(got == example.answer)
    return {task: round(sum(v) / len(v), 4) for task, v in hits.items()}


def filter_examples(examples: list, answer: str) -> list:
    """Keep only the examples whose answer matches, case-insensitively."""

    wanted = answer.strip().lower()
    return [e for e in examples if e.answer.strip().lower() == wanted]


def build_prompt(tok, example, device, spec: VisualSpec):
    text = tok.apply_chat_template(
        [{"role": "user", "content": spec.placeholder + example.question}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    return tok(text, return_tensors="pt")["input_ids"].to(device)


def debug_generations(
    model, tok, encoder, projector, examples, device, n, spec: VisualSpec, parser
) -> None:
    """Print what the model actually says, to tell a decode bug from a mapping bug.

    The examples are sampled with a seeded shuffle (see ``sample_subset``): the
    first n of a split are all one answer, which flatters a model with a colour
    prior.
    """

    examples = sample_subset(list(examples), n)
    features = spec.prepare(torch.cat([encoder.encode([e.image]) for e in examples], dim=0))
    for i, example in enumerate(examples):
        prompt_ids = build_prompt(tok, example, device, spec)
        answer = generate_answer(
            model, tok, projector, prompt_ids, features[i : i + 1], device, parser
        )
        print(
            f"[{example.task}] expected={example.answer!r} got={answer!r} "
            f"q={example.question[:70]!r}"
        )


def debug_logits(
    model, tok, encoder, projector, examples, device, n, spec: VisualSpec, parser
) -> None:
    """Compare teacher-forced top-k with greedy decoding on the same examples.

    This separates two failures that look identical from the outside:

    - teacher-forced top-1 is the answer but greedy is not -> the model learned
      and the generation path is wrong (cache, masks, or prompt handling);
    - teacher-forced top-1 is also wrong -> the model never learned, and the
      problem is optimisation or capacity rather than decoding.

    The examples are sampled evenly; the splits are ordered by answer.
    """

    examples = sample_subset(list(examples), n)
    features = spec.prepare(torch.cat([encoder.encode([e.image]) for e in examples], dim=0))
    embed = model.get_input_embeddings()
    teacher_forced = 0
    for i, example in enumerate(examples):
        prompt_ids = build_prompt(tok, example, device, spec)
        answer_ids = tok(
            example.answer + tok.eos_token, add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(device)
        ids = torch.cat([prompt_ids, answer_ids], dim=1)
        with torch.no_grad():
            visual = projector(features[i : i + 1].float())
            spliced = splice(ids, visual, IMAGE_PAD, embed.weight)
            logits = model(inputs_embeds=spliced, attention_mask=torch.ones_like(ids)).logits
        position = prompt_ids.shape[1] - 1
        probabilities = logits[0, position].float().softmax(dim=-1)
        top = torch.topk(probabilities, 5)
        top_tokens = [
            (tok.decode([int(token)]), round(float(p), 3))
            for token, p in zip(top.indices, top.values, strict=True)
        ]
        greedy = generate_answer(
            model, tok, projector, prompt_ids, features[i : i + 1], device, parser
        )
        top_answer = parser(str(top_tokens[0][0]))
        teacher_forced += int(top_answer == example.answer)
        print(
            f"[{example.task}] expected={example.answer!r} "
            f"teacher_forced_top1={top_tokens[0][0]!r} greedy={greedy!r} "
            f"top5={top_tokens}"
        )
    print(f"teacher-forced top-1 correct: {teacher_forced}/{len(examples)}", flush=True)


def chance_rates(examples) -> dict[str, float]:
    """Guessing rate per task, from the distinct answers the test split contains."""

    answers: dict[str, set[str]] = {}
    for example in examples:
        answers.setdefault(example.task, set()).add(example.answer)
    return {task: 1.0 / len(options) for task, options in answers.items()}


def answer_breakdown(examples, indices, correct) -> dict[str, float]:
    """Accuracy of the correct condition, split by answer value.

    The count task is the reason this exists: train and val use counts 1-4 while
    test uses 1-5, so an aggregate score cannot distinguish "the model cannot
    count" from "the model has never seen five".
    """

    buckets: dict[str, list[bool]] = {}
    for i, hit in zip(indices, correct, strict=True):
        buckets.setdefault(examples[i].answer, []).append(bool(hit))
    return {answer: round(sum(v) / len(v), 4) for answer, v in sorted(buckets.items())}


def generate_text_answer(model, tok, prompt_ids, device, parser=normalise_answer):
    """Answer from the text-only prompt (the no-tokens control), new tokens only.

    ``model.generate(input_ids=...)`` returns the prompt plus the answer; decoding
    all of it made this control score 0 regardless of the model (DECISIONS/0055).
    """

    with torch.no_grad():
        generated = generate_new_tokens(
            model,
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=8,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    return parser(tok.decode(generated[0], skip_special_tokens=True))


def mismatched_partners(examples, indices, seed: int) -> dict[int, int]:
    """Pair each example with another image whose answer differs.

    A seeded permutation of the task's examples; each example takes the next one
    in that order with a different answer. Picking the first such example in list
    order gave almost every example the same partner (DECISIONS/0055). An example
    is its own partner only when no other answer exists in the task.
    """

    order = list(indices)
    random.Random(seed).shuffle(order)
    n = len(order)
    partners = {}
    for position, i in enumerate(order):
        partners[i] = i
        for offset in range(1, n):
            j = order[(position + offset) % n]
            if examples[j].answer != examples[i].answer:
                partners[i] = j
                break
    return partners


def evaluate(
    model,
    tok,
    encoder,
    projector,
    examples,
    device,
    spec: VisualSpec,
    parser=normalise_answer,
    *,
    partner_seed: int,
):
    features = spec.prepare(torch.cat([encoder.encode([e.image]) for e in examples], dim=0))
    blank = Image.new("RGB", (448, 448), (255, 255, 255))
    blank_features = spec.prepare(encoder.encode([blank]))

    prompts = []
    text_prompts = []
    for example in examples:
        text = tok.apply_chat_template(
            [{"role": "user", "content": spec.placeholder + example.question}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        prompts.append(tok(text, return_tensors="pt")["input_ids"].to(device))
        text = tok.apply_chat_template(
            [{"role": "user", "content": example.question}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        text_prompts.append(tok(text, return_tensors="pt")["input_ids"].to(device))

    untrained = Projector(input_width=4096, reader_width=2048).to(device)
    per_task = {}
    breakdown = {}
    for task in ("color", "shape", "count"):
        indices = [i for i, e in enumerate(examples) if e.task == task]
        correct, blank_c, mismatched_c, no_tokens_c, untrained_c = [], [], [], [], []
        partners = mismatched_partners(examples, indices, partner_seed)
        for i in indices:
            example = examples[i]
            answer = generate_answer(
                model, tok, projector, prompts[i], features[i : i + 1], device, parser
            )
            correct.append(answer == example.answer)

            answer = generate_answer(
                model, tok, projector, prompts[i], blank_features, device, parser
            )
            blank_c.append(answer == example.answer)

            j = partners[i]
            answer = generate_answer(
                model, tok, projector, prompts[i], features[j : j + 1], device, parser
            )
            mismatched_c.append(answer == example.answer)

            answer = generate_text_answer(model, tok, text_prompts[i], device, parser)
            no_tokens_c.append(answer == example.answer)

            answer = generate_answer(
                model, tok, untrained, prompts[i], features[i : i + 1], device, parser
            )
            untrained_c.append(answer == example.answer)

        breakdown[task] = answer_breakdown(examples, indices, correct)
        per_task[task] = {
            "correct": correct,
            "blank": blank_c,
            "mismatched": mismatched_c,
            "no_tokens": no_tokens_c,
            "untrained": untrained_c,
        }

    report = g1_report(per_task, chance_rates(examples))
    return {
        "report": report,
        "g1_pass": g1_pass(report),
        "mismatched_partner_seed": partner_seed,
        "per_task": per_task,
        "answer_breakdown": breakdown,
    }


def sweep_summary(trainer, window: int = 25) -> dict:
    """Loss and gradient-norm summary for one sweep point.

    The gradient norm is the diagnostic: if it stays near zero the projector is
    not receiving signal through the frozen reader, and no learning rate will
    fix that.
    """

    losses = trainer.losses[-window:]
    norms = [float(n) for n in list(trainer.grad_norms)[-window:]]
    return {
        "final_loss": trainer.losses[-1] if trainer.losses else None,
        "mean_loss_last_window": sum(losses) / len(losses) if losses else None,
        "mean_grad_norm": sum(norms) / len(norms) if norms else None,
        "max_grad_norm": max(norms) if norms else None,
    }


def freeze_reader(model) -> dict[str, str]:
    """Freeze the reader and return its parameter hashes for the after-run check.

    Without this every step computed weight gradients for the whole reader, which
    the optimizer never used (DECISIONS/0055 NOTES).
    """

    freeze(model)
    return parameter_hashes(model)


def check_frozen(model, hashes: dict[str, str]) -> None:
    assert_frozen(model, hashes)


def kernel_category(name: str) -> str:
    lowered = name.lower()
    if any(k in lowered for k in ("gemm", "cutlass", "xmma", "cublas", "matmul")):
        return "matmul"
    if any(k in lowered for k in ("flash", "fmha", "attention", "attn")):
        return "attention"
    if "memcpy" in lowered or "memset" in lowered:
        return "memory"
    return "other"


def profile_one_step(trainer) -> dict:
    """GPU kernel time for one training step, by category and top kernels."""

    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        trainer.train(max_steps=trainer.step + 1)
        torch.cuda.synchronize()
    rows = []
    for event in prof.key_averages():
        if event.device_type != DeviceType.CUDA:
            continue
        total_us = float(getattr(event, "device_time_total", 0.0) or 0.0)
        if total_us > 0:
            rows.append((total_us / 1e3, event.count, event.key))
    rows.sort(reverse=True)
    categories: dict[str, float] = {}
    for ms, _, name in rows:
        cat = kernel_category(name)
        categories[cat] = categories.get(cat, 0.0) + ms
    return {
        "gpu_ms_total": round(sum(r[0] for r in rows), 1),
        "by_category_ms": {k: round(v, 1) for k, v in sorted(categories.items())},
        "top": [[round(ms, 1), count, name[:120]] for ms, count, name in rows[:25]],
    }


# Frozen before any candidate was measured (DECISIONS/0058).
GATE_GRAD_FACTOR = 2.0
GATE_GRAD_ABS = 1e-3
GATE_LOSS_REL = 1e-3
GATE_MIN_SPEEDUP = 0.03


def grad_gate(*, noise_floor: float, cross: float, loss_rel: float, speedup: float) -> dict:
    """Accept a speed change only if it moves the gradient no more than noise does."""

    bound = GATE_GRAD_FACTOR * noise_floor if noise_floor > 0 else GATE_GRAD_ABS
    verdict = {
        "grad": cross <= bound,
        "loss": loss_rel <= GATE_LOSS_REL,
        "speed": speedup >= GATE_MIN_SPEEDUP,
    }
    verdict["pass"] = all(verdict.values())
    return verdict


def grad_check(trainer, model, baseline: set[str], candidate: set[str], repeats: int) -> dict:
    """Interleaved in-process A/B of one step's loss, gradient and GPU time."""

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm() / b.norm())

    runs: dict[str, list] = {"baseline": [], "candidate": []}
    for _ in range(repeats):
        for name, switches in (("baseline", baseline), ("candidate", candidate)):
            apply_speed(model, switches)
            torch.cuda.synchronize()
            started = time.perf_counter()
            loss, grad = trainer.loss_and_grad(step=0)
            torch.cuda.synchronize()
            runs[name].append((loss, grad, time.perf_counter() - started))
    apply_speed(model, baseline)
    base, cand = runs["baseline"], runs["candidate"]
    floor = max(
        (rel(base[i][1], base[j][1]) for i in range(repeats) for j in range(i + 1, repeats)),
        default=0.0,
    )
    cross = max(rel(c[1], b[1]) for c in cand for b in base)
    loss_rel = max(abs(c[0] - b[0]) / abs(b[0]) for c in cand for b in base)
    # The first pair absorbs warm-up; time on the rest when there is a rest.
    tail = slice(1, None) if repeats > 1 else slice(None)
    base_s = median(r[2] for r in base[tail])
    cand_s = median(r[2] for r in cand[tail])
    speedup = 1 - cand_s / base_s
    return {
        "baseline": sorted(baseline),
        "candidate": sorted(candidate),
        "repeats": repeats,
        "baseline_losses": [r[0] for r in base],
        "candidate_losses": [r[0] for r in cand],
        "grad_noise_floor_rel": floor,
        "grad_cross_rel": cross,
        "loss_rel": loss_rel,
        "baseline_step_s": round(base_s, 4),
        "candidate_step_s": round(cand_s, 4),
        "speedup": round(speedup, 4),
        "gate": grad_gate(noise_floor=floor, cross=cross, loss_rel=loss_rel, speedup=speedup),
    }


# Adopted by the owner on 2026-12-07 (DECISIONS/0058), replacing the noise-floor gate.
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


@contextlib.contextmanager
def fp32_reference(trainer, model):
    """Run step 0 with the reader, projector inputs and maths in fp32, then restore.

    bf16 -> fp32 -> bf16 is lossless, so every weight comes back bit for bit; the
    caller's frozen-hash check confirms it.
    """

    dtypes = {name: t.dtype for name, t in model.named_parameters()}
    buffer_dtypes = {
        (id(module), name): buf.dtype
        for module in model.modules()
        for name, buf in module._buffers.items()
        if buf is not None
    }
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
        for module in model.modules():
            for name, buf in module._buffers.items():
                key = (id(module), name)
                if buf is not None and key in buffer_dtypes:
                    module._buffers[name] = buf.to(buffer_dtypes[key])


def precision_check(trainer, model, repeats: int, stack: set[str] | None = None) -> dict:
    """Distance of bf16 and of each speed switch from an fp32 reference gradient."""

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm() / b.norm())

    with fp32_reference(trainer, model):
        reference = [trainer.loss_and_grad(step=0) for _ in range(repeats)]
    ref_loss, ref_grad = reference[0]
    result = {
        "repeats": repeats,
        "fp32_loss": ref_loss,
        "fp32_self_rel": max(rel(g, ref_grad) for _, g in reference[1:]) if repeats > 1 else 0.0,
        "variants": {},
    }
    variants = [("bf16", set())] + [(k, {k}) for k in sorted(SPEED_SWITCHES)]
    if stack:
        variants.append(("+".join(sorted(stack)), set(stack)))
    for name, switches in variants:
        apply_speed(model, switches)
        runs = [trainer.loss_and_grad(step=0) for _ in range(repeats)]
        result["variants"][name] = {
            "loss": [r[0] for r in runs],
            "loss_rel_vs_fp32": max(abs(r[0] - ref_loss) / abs(ref_loss) for r in runs),
            "grad_rel_vs_fp32": [rel(r[1], ref_grad) for r in runs],
        }
    apply_speed(model, set())
    base = result["variants"]["bf16"]["grad_rel_vs_fp32"]
    for name, variant in result["variants"].items():
        if name != "bf16":
            variant["gate"] = fp32_gate(
                baseline_grad=base,
                candidate_grad=variant["grad_rel_vs_fp32"],
                candidate_loss_rel=variant["loss_rel_vs_fp32"],
            )
    return result


def identity_fingerprint(trainer) -> dict:
    """Exact losses and a hash of the projector's bytes, for bitwise run comparison.

    An optimisation is accepted only if this is unchanged (DECISIONS/0058).
    """

    digest = hashlib.sha256()
    for name, tensor in sorted(trainer.projector.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return {"losses": [float(x) for x in trainer.losses], "projector_sha256": digest.hexdigest()}


def micro_batches_per_step(micro_batch: int, n_micro_batches: int) -> int:
    return min(TRAIN_HPARAMS["target_global_batch"] // micro_batch, n_micro_batches)


def run_config(args, *, n_micro_batches: int, reader_attn: str, encoder_attn: str) -> dict:
    """The resolved config with the values this run actually used.

    The Config defaults are only a starting point; the CLI overrides them, so the
    record takes the training values from ``args`` and the attention backends from
    the loaded modules.
    """

    config = resolve_config(Config())
    training = config["training"]
    training["seeds"] = [args.seed]
    training["lr"] = [float(x) for x in args.lr_sweep.split(",")] if args.lr_sweep else args.lr
    training["micro_batch"] = args.micro_batch
    training["max_steps"] = args.max_steps
    training["global_batch"] = args.micro_batch * micro_batches_per_step(
        args.micro_batch, n_micro_batches
    )
    training["warmup_steps"] = TRAIN_HPARAMS["warmup_steps"]
    training["weight_decay"] = TRAIN_HPARAMS["weight_decay"]
    training["betas"] = list(TRAIN_HPARAMS["betas"])
    training["grad_clip"] = TRAIN_HPARAMS["grad_clip"]
    config["reader"]["attn_backend"] = reader_attn
    config["encoder"]["attn_backend"] = encoder_attn
    config["run_args"] = dict(vars(args))
    return config


def runtime_facts(model, projector, spec) -> dict:
    """Dimensions read from the loaded modules, not assumed."""

    return {
        "n_visual_tokens": spec.n_tokens,
        "reader_hidden_size": model.config.hidden_size,
        "projector_input_width": projector.input_width,
        "projector_hidden_width": projector.hidden_width,
        "projector_output_width": projector.reader_width,
        "derived_at_runtime": True,
    }


def build_record(root: Path, outcome: str, config: dict, runtime: dict) -> RunRecord:
    return RunRecord(
        root,
        dry_run=False,
        config=config,
        runtime=runtime,
        chat_template=CHAT_TEMPLATE,
        outcome=outcome,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--probe-steps",
        type=int,
        default=None,
        help="time N steps (plus 2 untimed warmup) and exit; writes no checkpoint",
    )
    parser.add_argument(
        "--speed",
        default="",
        help=f"comma-separated speed switches to turn on: {sorted(SPEED_SWITCHES)}",
    )
    parser.add_argument(
        "--grad-check",
        type=int,
        default=0,
        help="A/B the --candidate switches against --speed for N interleaved repeats and exit",
    )
    parser.add_argument("--candidate", default="", help="speed switches for --grad-check")
    parser.add_argument(
        "--precision-check",
        type=int,
        default=0,
        help="compare bf16 and every speed switch with an fp32 step-0 gradient, N repeats; exit",
    )
    parser.add_argument(
        "--profile-step",
        action="store_true",
        help="with --probe-steps: after timing, profile one more step and print a kernel table",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from artifacts/m1b/seed<seed>/projector.pt instead of restarting",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="print a progress line every N steps (0 silences)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=200,
        help="write a checkpoint every N steps so --resume has a recent state (0 disables)",
    )
    parser.add_argument(
        "--no-trim-logits",
        action="store_true",
        help="project the vocabulary at every position; baseline for the logits-trim optimization",
    )
    parser.add_argument(
        "--eval-split",
        choices=("train", "val", "test"),
        default="test",
        help="which split to evaluate; train is the diagnostic for memorisation",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=None,
        help="evaluate only the first N examples of the split",
    )
    parser.add_argument(
        "--debug-generations",
        type=int,
        default=0,
        help="print N expected-vs-generated answers and exit; no full evaluation",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="append loss, gradient norm and step time to metrics.jsonl every N steps",
    )
    parser.add_argument(
        "--track-grad-norm",
        action="store_true",
        help="log the projector's gradient norm (costs one device sync per step)",
    )
    parser.add_argument(
        "--lr-sweep",
        type=str,
        default=None,
        help="comma-separated learning rates; run each for --max-steps and compare",
    )
    parser.add_argument(
        "--parser",
        choices=("exact", "first-line"),
        default="exact",
        help="answer normaliser; exact is the frozen G1 rule",
    )
    parser.add_argument(
        "--filter-answer",
        type=str,
        default=None,
        help="restrict debug runs to examples with this answer, e.g. magenta",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="train and print the loss/gradient summary, but skip the G1 evaluation",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="score greedy exact match on a fixed 64-example subset every N steps",
    )
    parser.add_argument(
        "--no-output-scale",
        action="store_true",
        help="skip matching the projector output RMS to the reader's embedding RMS",
    )
    parser.add_argument(
        "--visual-tokens",
        type=int,
        choices=(256, 1),
        default=256,
        help="256 merged patches (shipped) or 1 mean-pooled token (test-only ablation)",
    )
    parser.add_argument(
        "--debug-logits",
        type=int,
        default=0,
        help="print teacher-forced top-5 against greedy decoding for N examples",
    )
    args = parser.parse_args()
    answer_norm = answer_parser(args.parser)

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    print("arch_list:", torch.cuda.get_arch_list())
    print(
        "device:",
        torch.cuda.get_device_name(0),
        "memory_gb:",
        round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
    )

    tok, model = load_reader()
    model = model.to("cuda")
    reader_hashes = freeze_reader(model)
    speed = {x for x in args.speed.split(",") if x}
    apply_speed(model, speed)
    encoder_attn = "eager"
    encoder = K3VisionEncoder(
        weights=str(K3_WEIGHTS),
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation=encoder_attn,
    )

    spec = VISUAL_SPECS[args.visual_tokens]
    dataset = generate_m1_dataset(seed=0)
    train_features = spec.prepare(
        torch.cat([encoder.encode([e.image]) for e in dataset.train], dim=0)
    )
    base = build_batches(dataset.train, train_features, tok, "cuda", args.micro_batch, spec)
    del train_features
    # The benchmark split is fixed; the order it is presented in varies per seed.
    random.Random(args.seed).shuffle(base)

    def config_for_record() -> dict:
        return run_config(
            args,
            n_micro_batches=len(base),
            reader_attn=model.config._attn_implementation,
            encoder_attn=encoder_attn,
        )

    def make_trainer(lr: float) -> Trainer:
        set_seeds(args.seed)
        projector = Projector(input_width=4096, reader_width=2048)
        trainer = Trainer(
            model,
            projector,
            base,
            micro_batches_per_step=micro_batches_per_step(args.micro_batch, len(base)),
            base_lr=lr,
            warmup_steps=TRAIN_HPARAMS["warmup_steps"],
            max_steps=args.max_steps,
            weight_decay=TRAIN_HPARAMS["weight_decay"],
            betas=TRAIN_HPARAMS["betas"],
            grad_clip=TRAIN_HPARAMS["grad_clip"],
            placeholder_id=IMAGE_PAD,
            device="cuda",
            dtype=torch.bfloat16,
            cycle=True,
            trim_logits=not args.no_trim_logits,
            track_grad_norm=args.track_grad_norm,
        )
        if not args.no_output_scale:
            scale = calibrate_output_scale(
                projector, model.get_input_embeddings().weight, base[0].features
            )
            print(f"output_scale: {scale:.6g}", flush=True)
        return trainer

    if args.lr_sweep:
        rows = []
        for lr in (float(x) for x in args.lr_sweep.split(",")):
            trainer = make_trainer(lr)
            started = time.perf_counter()
            trainer.train(max_steps=args.max_steps)
            row = {
                "lr": lr,
                "elapsed_s": round(time.perf_counter() - started, 1),
                **sweep_summary(trainer),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
        record = build_record(
            Path(f"experiments/m1b_train/seed{args.seed}"),
            f"M1b: LR sweep over {len(rows)} values",
            config_for_record(),
            runtime_facts(model, trainer.projector, spec),
        )
        record.gpu_hours = round(sum(r["elapsed_s"] for r in rows) / 3600, 4)
        record.write()
        record.append_metric({"event": "m1b_lr_sweep", "seed": args.seed, "rows": rows})
        print(f"{'lr':>10} {'final':>10} {'mean last 25':>13} {'mean gnorm':>12}")
        for row in rows:
            gnorm = "n/a" if row["mean_grad_norm"] is None else f"{row['mean_grad_norm']:.3e}"
            print(
                f"{row['lr']:>10.0e} {row['final_loss']:>10.4f} "
                f"{row['mean_loss_last_window']:>13.4f} {gnorm:>12}"
            )
        return 0

    trainer = make_trainer(args.lr)

    if args.precision_check:
        stack = {x for x in args.candidate.split(",") if x}
        result = precision_check(trainer, model, args.precision_check, stack)
        result["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        record = build_record(
            Path("experiments/m1_speed/precision_check"),
            "M1 speed: bf16 and speed switches against an fp32 reference",
            config_for_record(),
            runtime_facts(model, trainer.projector, spec),
        )
        record.write()
        record.append_metric({"event": "m1_precision_check", **result})
        print(json.dumps(result, indent=2), flush=True)
        check_frozen(model, reader_hashes)
        return 0

    if args.grad_check:
        candidate = {x for x in args.candidate.split(",") if x}
        result = grad_check(trainer, model, speed, candidate, args.grad_check)
        result["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        record = build_record(
            Path("experiments/m1_speed/grad_check"),
            f"M1 speed gate: {sorted(candidate)} vs {sorted(speed)}",
            config_for_record(),
            runtime_facts(model, trainer.projector, spec),
        )
        record.write()
        record.append_metric({"event": "m1_grad_check", **result})
        print(json.dumps(result, indent=2), flush=True)
        check_frozen(model, reader_hashes)
        return 0

    if args.debug_logits or args.debug_generations:
        # Fail fast: the diagnostics run after training, so a wiring error there
        # would otherwise surface only after the whole run. Rehearse them once on
        # the untrained projector, with a single example, and say so.
        with contextlib.redirect_stdout(io.StringIO()):
            if args.debug_logits:
                debug_logits(
                    model,
                    tok,
                    encoder,
                    trainer.projector,
                    dataset.train[:1],
                    "cuda",
                    1,
                    spec,
                    answer_norm,
                )
            else:
                debug_generations(
                    model,
                    tok,
                    encoder,
                    trainer.projector,
                    dataset.train[:1],
                    "cuda",
                    1,
                    spec,
                    answer_norm,
                )
        print("diagnostic self-check ok", flush=True)

    fixed = None
    if args.eval_every > 0:
        fixed = build_fixed_eval(tok, encoder, dataset.train, "cuda", spec)
        print(
            "fixed eval subset: "
            + json.dumps(
                {t: sum(1 for e in fixed[0] if e.task == t) for t in ("color", "shape", "count")}
            ),
            flush=True,
        )

    started = time.perf_counter()
    checkpoint = Path(f"artifacts/m1b/seed{args.seed}/projector.pt")
    progress = ProgressPrinter(
        total=args.max_steps, every=args.progress_every, label=f"[seed {args.seed}]"
    )
    train_started = time.perf_counter()
    record = build_record(
        Path(f"experiments/m1b_train/seed{args.seed}"),
        "M1b: G1 evaluation only" if args.eval_only else "M1b: training + G1 evaluation",
        config_for_record(),
        runtime_facts(model, trainer.projector, spec),
    )
    record.write()

    def on_step(info: dict) -> None:
        progress({**info, "elapsed_s": time.perf_counter() - train_started})
        if args.log_every > 0 and info["step"] % args.log_every == 0:
            record.append_metric(
                {
                    "event": "m1b_step",
                    "seed": args.seed,
                    "step": info["step"],
                    "loss": info["loss"],
                    "grad_norm": info["grad_norm"],
                    "step_s": info["step_s"],
                    "base_lr": args.lr,
                    "lr_applied": info["lr"],
                }
            )
        if fixed is not None and info["step"] % args.eval_every == 0:
            accuracy = exact_match(model, tok, trainer.projector, *fixed, "cuda", answer_norm)
            record.append_metric(
                {
                    "event": "m1b_acc",
                    "seed": args.seed,
                    "step": info["step"],
                    "accuracy": accuracy,
                    "loss": info["loss"],
                }
            )
            print(
                f"[seed {args.seed}]  acc {json.dumps(accuracy)} at step {info['step']}", flush=True
            )
        if (
            args.save_every > 0
            and info["step"] % args.save_every == 0
            and info["step"] != args.max_steps
        ):
            trainer.save_checkpoint(checkpoint)
            print(
                f"[seed {args.seed}]  checkpoint at step {info['step']}/{args.max_steps}",
                flush=True,
            )

    if args.probe_steps is not None:
        probe = trainer.probe(args.probe_steps)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        probe["peak_rss_mb"] = round(usage.ru_maxrss / 1024, 1)
        probe["elapsed_s"] = round(time.perf_counter() - started, 2)
        probe["seed"] = args.seed
        probe["micro_batch"] = args.micro_batch
        probe["trim_logits"] = not args.no_trim_logits
        probe["identity"] = identity_fingerprint(trainer)
        if args.profile_step:
            # After the timed steps and the fingerprint, so neither is perturbed.
            probe["kernels"] = profile_one_step(trainer)
        record = build_record(
            Path(f"experiments/m1b_probe/micro{args.micro_batch}"),
            f"M1b probe: micro batch {args.micro_batch}, {args.probe_steps} timed steps",
            config_for_record(),
            runtime_facts(model, trainer.projector, spec),
        )
        record.gpu_hours = round(probe["elapsed_s"] / 3600, 4)
        record.write()
        record.append_metric({"event": "m1b_probe", **probe})
        print(json.dumps(probe, indent=2))
        return 0

    trainer.on_step = on_step
    if args.eval_only:
        state = torch.load(checkpoint, weights_only=False)
        projector_state = state["projector"]
        if "output_scale" not in projector_state:
            print(
                "warning: checkpoint predates output scaling; loading with output_scale = 1.0",
                flush=True,
            )
            trainer.projector.load_state_dict(projector_state, strict=False)
        else:
            trainer.projector.load_state_dict(projector_state)
        trainer.step = state["step"]
    elif args.resume:
        if not checkpoint.exists():
            raise SystemExit(f"--resume but no checkpoint at {checkpoint}")
        trainer.load_state_dict(torch.load(checkpoint, weights_only=False))
        print(f"resumed at step {trainer.step}/{args.max_steps}", flush=True)
        trainer.train(max_steps=args.max_steps)
        trainer.save_checkpoint(checkpoint)
    else:
        trainer.train(max_steps=args.max_steps)
        trainer.save_checkpoint(checkpoint)

    split = sample_subset(list(getattr(dataset, args.eval_split)), args.eval_limit)
    debugging = bool(args.debug_logits or args.debug_generations)
    if args.filter_answer and not debugging:
        raise SystemExit(
            "--filter-answer only applies to --debug-logits/--debug-generations; "
            "refusing to shrink a G1 evaluation"
        )
    if args.filter_answer:
        split = filter_examples(split, args.filter_answer)
        if not split:
            raise SystemExit(f"--filter-answer {args.filter_answer!r} matched no examples")

    if args.no_eval:
        norms = [float(n) for n in list(trainer.grad_norms)[-25:]]
        losses = trainer.losses[-25:]
        print(
            json.dumps(
                {
                    "seed": args.seed,
                    "steps": trainer.step,
                    "final_loss": trainer.losses[-1],
                    "mean_loss_last_25": sum(losses) / len(losses) if losses else None,
                    "mean_grad_norm_last_25": sum(norms) / len(norms) if norms else None,
                    "max_grad_norm_last_25": max(norms) if norms else None,
                    "median_step_s": float(median(trainer.step_times))
                    if trainer.step_times
                    else None,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.debug_logits:
        debug_logits(
            model,
            tok,
            encoder,
            trainer.projector,
            split,
            "cuda",
            args.debug_logits,
            spec,
            answer_norm,
        )
        return 0

    if args.debug_generations:
        debug_generations(
            model,
            tok,
            encoder,
            trainer.projector,
            split,
            "cuda",
            args.debug_generations,
            spec,
            answer_norm,
        )
        return 0

    eval_result = evaluate(
        model,
        tok,
        encoder,
        trainer.projector,
        split,
        "cuda",
        spec,
        answer_norm,
        partner_seed=args.seed,
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    summary = {
        "seed": args.seed,
        "max_steps": args.max_steps,
        "micro_batch": args.micro_batch,
        "trim_logits": not args.no_trim_logits,
        "eval_split": args.eval_split,
        "parser": args.parser,
        "eval_limit": args.eval_limit,
        "final_loss": trainer.losses[-1] if trainer.losses else None,
        "loss_every_100": trainer.losses[::100] if trainer.losses else [],
        "eval": eval_result,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "peak_rss_mb": round(usage.ru_maxrss / 1024, 1),
        "max_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1),
    }

    # run.json was written before training so step metrics could be appended as
    # the run progressed; rewrite it now that the GPU time is known (one GPU).
    record.gpu_hours = round(summary["elapsed_s"] / 3600, 4)
    record.write()
    check_frozen(model, reader_hashes)
    record.append_metric(
        {"event": "frozen_hash", "seed": args.seed, "ok": True, "n_tensors": len(reader_hashes)}
    )
    record.append_metric(
        {
            "event": "m1b",
            "seed": args.seed,
            "parser": args.parser,
            "max_steps": args.max_steps,
            "micro_batch": args.micro_batch,
            "final_loss": summary["final_loss"],
            "g1_pass": eval_result["g1_pass"],
            "elapsed_s": summary["elapsed_s"],
            "peak_rss_mb": summary["peak_rss_mb"],
            "max_gpu_memory_mb": summary["max_gpu_memory_mb"],
        }
    )
    record.append_metric(
        {
            "event": "g1",
            "seed": args.seed,
            "g1_pass": eval_result["g1_pass"],
            "eval_split": args.eval_split,
            "parser": args.parser,
            "answer_breakdown": eval_result["answer_breakdown"],
            "report": eval_result["report"],
        }
    )
    record.append_metric(
        {"event": "g1_raw", "seed": args.seed, "per_task": eval_result["per_task"]}
    )

    print(
        json.dumps(
            {
                **summary,
                "eval": {
                    "report": eval_result["report"],
                    "g1_pass": eval_result["g1_pass"],
                    "answer_breakdown": eval_result["answer_breakdown"],
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
