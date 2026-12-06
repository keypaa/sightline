"""Measure the achievable bf16 matmul throughput and memory bandwidth of a GPU.

The datasheet peak is not reachable in practice; this gives the ceiling the M1
step time is compared against. Shapes include the reader's own linear layers at
the M1 micro-batch, so the number reflects the matmuls the step actually runs.

    PYTHONPATH=src python tools/bench_matmul.py --tokens 2208
"""

from __future__ import annotations

import argparse
import json

import torch


def time_ms(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def matmul_tflops(m: int, k: int, n: int, iters: int) -> float:
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    ms = time_ms(lambda: a @ b, iters)
    return 2 * m * k * n / (ms / 1e3) / 1e12


def copy_gbps(n_bytes: int, iters: int) -> float:
    src = torch.empty(n_bytes, device="cuda", dtype=torch.uint8)
    dst = torch.empty_like(src)
    ms = time_ms(lambda: dst.copy_(src), iters)
    return 2 * n_bytes / (ms / 1e3) / 1e9


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2208, help="micro-batch x sequence length")
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    t = args.tokens
    # Reader linears (Qwen3-1.7B config.json): q/o 2048x2048, k/v 2048x1024,
    # gate/up 2048x6144, down 6144x2048. Backward input-grad uses the transpose.
    shapes = {
        "square_8192": (8192, 8192, 8192),
        "q_or_o": (t, 2048, 2048),
        "k_or_v": (t, 2048, 1024),
        "gate_or_up": (t, 2048, 6144),
        "down": (t, 6144, 2048),
    }
    result = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "tokens": t,
        "tflops": {name: round(matmul_tflops(*s, args.iters), 1) for name, s in shapes.items()},
        "copy_gbps": round(copy_gbps(1 << 30, 20), 1),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
