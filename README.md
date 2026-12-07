# Sightline

Sightline retrofits vision onto a text-only LLM. A frozen vision tower feeds a small trainable projector into a frozen reader. The project measures honestly whether the reader then uses the image. The first pairing is the Kimi K3 MoonViT-V2 tower with the Qwen3-1.7B reader. The long-term target is DeepSeek-V4-Flash.

**Status:** M0 done (G0, `reports/g0.md`). M1 training is being re-run at the corrected learning rate. The G0 and G1 sign-offs are suspended until then (DECISIONS/0055). The codebase is being restructured into a generic package.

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
