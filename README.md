# Sightline

Sightline retrofits vision onto a text-only LLM. A frozen vision tower feeds a small trainable projector into a frozen reader. The project measures honestly whether the reader then uses the image. The first pairing is the Kimi K3 MoonViT-V2 tower with the Qwen3-1.7B reader. The long-term target is DeepSeek-V4-Flash.

**Status:** M0 done (G0, `reports/g0.md`, DECISIONS/0061). M1 done: G1 passes on colour and shape for all three seeds; count fails (`reports/g1.md`, DECISIONS/0062). Export done: seed 0 retrained with val selection loads as `SightlineVLM` and reproduces its G1 result item by item (DECISIONS/0065, 0066). Count fixed: with a one-line answer-format instruction, G1 passes on all three tasks for all three seeds, and m1c seed 0 is the shipped model (`reports/g1_m1c.md`, DECISIONS/0068, 0069). Next: M2a.

## Read next
- `AGENTS.md`: how work is done here, with the commands.
- `DECISIONS/`: dated decision records, which override everything else.
- `docs/sightline-project-document.md`: the roadmap and the gates.
- `reports/`: gate evidence.

## Layout
```
src/sightline/     the package (vendored Kimi towers in vision_k3/ and vision_k25/)
configs/           one JSON per run (reader, tower, projector, data, training)
tools/             command-line entry points (train, g1_report, build_m2a, ...)
modal/run_tool.py  runs any tool or pytest on a Modal A10G
tests/             unit/ and conformance/
DECISIONS/  docs/  reports/  experiments/ (run records)
artifacts/  data/  local only: weights, checkpoints, datasets
```

## Licence
The Kimi K3 and K2.6 vision towers are vendored under the Kimi licence. Its notice travels with any copy of those weights or that code.
