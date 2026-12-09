# 0070: Decontamination: pinned BLINK and MMMU-Pro images, the SSCD model, vectorised scoring, pyarrow

- **Date:** 2026-12-09
- **Status:** accepted
- **Branch:** `phase7-m2a`
- **Supersedes:** the [U] in 0046 ("MMMU-Pro and BLINK images … are not pinned yet"), and 0047's pairwise similarity callable (§4).

## Context
- **What 0046 requires:** SSCD decontamination of the M2a corpus against MMMU-Pro and BLINK, at a cosine of at least 0.95. Without it, G2 is contaminated by construction.
- **What 0047 built:** the interface (an exact layer, plus a pairwise `(Path, Path) → float` callable) but no model and no benchmark images.
- **The owner approved** (2026-12-09):
  - the three downloads below;
  - pyarrow, in an optional dependency group.

## Decision

### 1. Benchmark images, pinned [V, HF API, 2026-12-09]

| Benchmark | Repository @ revision | Licence | Download | Unique images |
|---|---|---|---|---|
| BLINK | `BLINK-Benchmark/BLINK` @ `a3666eb249237ba3d5eca8db21176cc47967e040` | Apache-2.0 | 0.77 GB | 7,331 |
| MMMU-Pro | `MMMU/MMMU_Pro` @ `0d7426df4ccb3d8704a992fe6850abee7c262127` | Apache-2.0 | 2.9 GB | 3,600 |

- **Where they live:** `artifacts/benchmarks/` (gitignored).
- **Extraction:** `tools/m2a_benchmark_images.py` reads every parquet file and takes every image column, the structs with a `bytes` field:
  - BLINK: `image_1`–`image_4`, both val and test;
  - MMMU-Pro: `image_1`–`image_7` from both "standard" sets, plus `image` from "vision".
- **Output:**
  - each unique image as `artifacts/benchmarks/images/<benchmark>/<sha256>`;
  - the hashes per benchmark in `docs/manifests/m2a_benchmark_images.json`, which is committed.
- **Every image opens with PIL** [V].

### 2. The SSCD model, pinned
- **File:** `sscd_disc_mixup.torchscript.pt`, from `https://dl.fbaipublicfiles.com/sscd-copy-detection/`.
- **Pins:** 98,791,638 bytes, SHA-256 `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56` [V]. It is MIT-licensed (`facebookresearch/sscd-copy-detection`) [V, LICENSE].
- **The hash is checked before loading** (`SscdEmbedder.load`), and a file with another hash is refused.
- **Preprocessing:** the SSCD README's `small_288` [S]: the short side resized to 288 (bilinear), then ImageNet normalisation. The descriptors are L2-normalised.
- **The threshold stays 0.95** (0046).

### 3. pyarrow 26.0.1, in an optional `m2a` group
- The benchmarks ship their images inside parquet files.
- pyarrow is pinned exactly in `[dependency-groups] m2a`, so the core install, the Modal image and the RTX box are unchanged.
- Only `tools/m2a_benchmark_images.py` needs it: `uv run --group m2a …`.

### 4. Vectorised scoring replaces the pairwise callable
- **Why:** a pairwise callable would mean one model call per pair, about 20k × 10.9k ≈ 218M pairs [I], which is impractical.
- **Instead:**
  - `sightline.m2a.sscd` embeds each image once (0.20 s per image on this machine's CPU [V]);
  - `best_matches` gives each corpus image's best cosine per benchmark with one chunked matrix product.
- **`find_contamination`** is now the exact layer only.
- **`similarity_rows`** adds the SSCD hits and does not repeat a pair the exact layer already reported.
- **Unchanged from 0047:**
  - both benchmarks are required;
  - the report names every benchmark, even with zero hits;
  - corpus files are never edited.
- **`tools/m2a_decontaminate.py`:**
  - reads `conversations.jsonl` plus the image cache, so it no longer needs the missing `fetched.jsonl` (0063);
  - writes `decontamination.jsonl` and `decontamination_report.json`;
  - caches the embeddings under `artifacts/benchmarks/sscd/`.
- **The report adds:**
  - the exact count;
  - the threshold;
  - the model and manifest hashes;
  - each benchmark's best-score distribution (max, p50, p99, p99.9, and the counts at or above 0.80 and 0.90), so a clean result can be read rather than assumed.
- **`build_m2a.py decontaminate` is removed,** with its dotted-callable loader, so there is one path.

## Verification
- **Unit tests** [V]: `test_m2a_sscd` (5) and `test_m2a_decontaminate` (rewritten: the exact layer, `similarity_rows`, the tool end to end with a stub embedder, the embedding cache, and refusing a missing benchmark).
- **Exact layer on the 20k corpus:** 0 of 19,962 images match either benchmark [V]. The SSCD result is in DECISIONS/0072.

## NOTES
- **BLINK includes COCO-derived images in several subtasks** [I, from the task list], so the SSCD layer, not the exact layer, is the one expected to find any overlap.
- **MMMU-Pro's apache-2.0 tag covers the dataset card.** The underlying exam images come from many publishers [I]. The images are used only to find and remove overlap, never to train.
