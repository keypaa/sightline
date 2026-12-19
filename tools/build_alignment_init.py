"""Build the token-alignment projector init on the box (DECISIONS/0096, gate 1 in 0097).

Kimi's ``embed_tokens`` (163,840 x 7168 bf16, 2.19 GB) is range-requested from its one
shard at the revision our K2.6 tower comes from; nothing else of the 595 GB checkpoint
is read. Then the shared vocabulary, the least-squares fit to the reader's embeddings,
the fold into Kimi's own projector, and the frozen gate-1 check. Writes, under --out:
``init.safetensors`` (bf16, as the snapshot's) and ``init.json`` (statistics, pins, SHA-256).

  PYTHONPATH=src python tools/build_alignment_init.py configs/replicate_qwen3-8b_k26.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_k3_vision import HttpSource, read_header  # noqa: E402

from sightline import alignment as a  # noqa: E402
from sightline.config import load_config  # noqa: E402
from sightline.io import file_sha256  # noqa: E402
from sightline.vision import tower_weights  # noqa: E402

KIMI = "moonshotai/Kimi-K2.6"
EMBED = "language_model.model.embed_tokens.weight"
CHUNK = 32 << 20
GATE = {"shared": 95367, "mse": (0.77, 0.89, 0.7814), "cosine": (0.36, 0.50, 0.4633), "tol": 0.01}


def say(text: str) -> None:
    print(text, flush=True)


def kimi_embeddings(src: HttpSource) -> torch.Tensor:
    index = json.loads(src.whole("model.safetensors.index.json"))
    shard = index["weight_map"][EMBED]
    n, header = read_header(src, shard)
    info = header[EMBED]
    lo, hi = info["data_offsets"]
    buf = bytearray()
    for start in range(lo, hi, CHUNK):
        buf += src.read(shard, 8 + n + start, 8 + n + min(start + CHUNK, hi) - 1)
        say(f"{EMBED}: {len(buf) / (hi - lo):6.1%}")
    flat = torch.frombuffer(buf, dtype=torch.bfloat16)
    return flat.reshape(info["shape"])


def reader_embeddings(cfg) -> tuple[torch.Tensor, dict[str, int]]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    r = cfg.reader
    index = json.loads(
        Path(
            hf_hub_download(r.model_id, "model.safetensors.index.json", revision=r.revision)
        ).read_text()
    )
    key = "model.embed_tokens.weight"
    shard = hf_hub_download(r.model_id, index["weight_map"][key], revision=r.revision)
    with safe_open(shard, framework="pt") as f:
        table = f.get_tensor(key)
    vocab = AutoTokenizer.from_pretrained(r.model_id, revision=r.revision).get_vocab()
    return table, vocab


def kimi_projector(cfg) -> dict[str, torch.Tensor]:
    with safe_open(str(tower_weights(cfg.tower)), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys() if k.startswith(a.SOURCE_PREFIX)}


def gate(n_shared: int, fit: a.Fit) -> dict[str, bool]:
    lo, hi, ref = GATE["mse"]
    clo, chi, cref = GATE["cosine"]
    return {
        "shared_tokens": n_shared == GATE["shared"],
        "relative_mse": lo <= fit.relative_mse <= hi and abs(fit.relative_mse - ref) <= GATE["tol"],
        "mean_cosine": clo <= fit.mean_cosine <= chi and abs(fit.mean_cosine - cref) <= GATE["tol"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--out", default="artifacts/replicate/init")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = HttpSource(KIMI, cfg.tower.revision)
    ranks = a.parse_tiktoken(src.whole("tiktoken.model").decode())
    table, vocab = reader_embeddings(cfg)
    kimi_ids, reader_ids = a.shared_vocab(ranks, vocab, a.byte_surface())
    say(f"shared tokens: {len(kimi_ids)}")
    source = kimi_embeddings(src)[kimi_ids].to(device)
    fit = a.fit_affine(source, table[reader_ids].to(device))
    say(f"relative MSE {fit.relative_mse:.4f}, mean cosine {fit.mean_cosine:.4f}")
    state = a.init_state({k: v.to(device) for k, v in kimi_projector(cfg).items()}, fit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.to(torch.bfloat16).contiguous().cpu() for k, v in state.items()},
        str(out / "init.safetensors"),
    )
    checks = gate(len(kimi_ids), fit)
    stats = {
        "n_shared_tokens": len(kimi_ids),
        "relative_mse": fit.relative_mse,
        "mean_cosine": fit.mean_cosine,
        "gate": checks,
        "gate_pass": all(checks.values()),
        "source": f"{KIMI}@{cfg.tower.revision}",
        "target": f"{cfg.reader.model_id}@{cfg.reader.revision}",
        "sha256": file_sha256(out / "init.safetensors"),
    }
    (out / "init.json").write_text(json.dumps(stats, indent=1))
    say(json.dumps(stats, indent=1))
    return 0 if stats["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
