#!/usr/bin/env bash
# Claim judging on the RTX PRO 6000 (DECISIONS/0074). Run from an empty folder:
#
#   hf buckets cp hf://buckets/keypa/sightline-runs/rtx/judge.sh . && bash judge.sh
#
# Needs uv, git, curl, an NVIDIA driver and `hf auth login` done once. It updates
# itself from the bucket, serves each verifier with vLLM in turn, judges the 0052
# sample (500 real + 500 planted claims, seed 0) and runs the blind reader with the
# first verifier. Resumable: rerun after a crash and only missing verdicts are
# asked. Each model's output is synced to the bucket as soon as it finishes.
#
#   SMOKE=1     5 real + 5 planted claims per model, into box_smoke/
#   NIGHTLY=1   vLLM's nightly build, in its own venv (.venv-vllm-nightly)
#   MODELS=...  the verifiers to run (default: both, in order)
#   IN=coco     read claims from m2a_grounding/coco/ (DECISIONS/0076); default m2a_grounding/
#   OUT=...     output folder under m2a_grounding/ (default box, or box_smoke with SMOKE=1)
#   SAMPLE_SEED the sample draw (default 0, as in 0052; 1 for the cap-3 gate, 0079)
set -euo pipefail
B=hf://buckets/keypa/sightline-runs
BRANCH="${BRANCH:-phase7-m2a}"
MODELS="${MODELS:-google/gemma-4-26B-A4B-it thinkingmachines/Inkling-2-Mini}"
BLIND="${BLIND:-google/gemma-4-26B-A4B-it}"
PORT="${PORT:-8000}"

# 1. Update this script from the bucket, and rerun the new copy if it changed.
mkdir -p rtx
hf buckets sync "$B/rtx" rtx --quiet
if [ -z "${JUDGE_UPDATED:-}" ] && ! cmp -s "$0" rtx/judge.sh; then
  echo "judge.sh changed in the bucket: running the new copy"
  JUDGE_UPDATED=1 exec bash rtx/judge.sh "$@"
fi
# Settings are read only after the update: an older copy that set OUT itself would
# hand that value to the new copy (2026-12-16: IN=coco OUT=box_coco wrote into box/).
if [ "${SMOKE:-0}" = 1 ]; then SAMPLE=5 OUT="${OUT:-box_smoke}"; else SAMPLE=500 OUT="${OUT:-box}"; fi
IN="${IN:-}"
SAMPLE_SEED="${SAMPLE_SEED:-0}"
SRC="m2a_grounding${IN:+/$IN}"   # where the claims live, in the bucket and here
echo "claims from $SRC, output to m2a_grounding/$OUT, $SAMPLE + $SAMPLE claims, sample seed $SAMPLE_SEED"
ROOT=$(pwd)

# 2. The code: sightline at $BRANCH, and vLLM in its own venv (out of the project).
[ -d sightline ] || git clone -q https://github.com/keypaa/sightline.git
git -C sightline fetch -q origin
git -C sightline checkout -q "$BRANCH"
git -C sightline pull -q --ff-only origin "$BRANCH"
if [ "${NIGHTLY:-0}" = 1 ]; then
  V=$ROOT/.venv-vllm-nightly
  [ -d "$V" ] || { uv venv -q -p 3.12 "$V"
    uv pip install -q -p "$V" -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly; }
else
  V=$ROOT/.venv-vllm
  [ -d "$V" ] || { uv venv -q -p 3.12 "$V"; uv pip install -q -p "$V" vllm "huggingface_hub[hf_xet]"; }
  # Gemma 4 and Inkling 2 Mini need a newer transformers than vLLM pins (as in tell).
  echo "transformers>=5.26" > "$ROOT/.tf-override.txt"
  uv pip install -q -p "$V" --override "$ROOT/.tf-override.txt" "transformers>=5.26"
fi
cd sightline
unset VIRTUAL_ENV   # uv runs the project's own .venv
uv sync -q

# 3. The claims, and the images they point at (checked against their SHA-256).
G=experiments/m2a_grounding
C=experiments/$SRC
mkdir -p "$G/$OUT" "$C" experiments/m2a_iter20k
hf buckets cp "$B/$SRC/claims.jsonl" "$C/claims.jsonl"
hf buckets cp "$B/$SRC/planted.jsonl" "$C/planted.jsonl"
hf buckets cp "$B/m2a_iter20k/conversations.jsonl" experiments/m2a_iter20k/conversations.jsonl
hf buckets sync "$B/m2a_grounding/$OUT" "$G/$OUT" --quiet || true   # resume
PYTHONPATH=src uv run python tools/build_m2a.py stage-images \
    --manifest experiments/m2a_iter20k/conversations.jsonl --workers 32 \
  || echo "!!! some images failed to download: their claims become error rows"

# 4. Each verifier in turn: serve it, judge, stop it, sync.
SERVER=""
# Never fails: under `set -e` a non-zero status here would end the whole run.
stop_server() {
  if [ -n "$SERVER" ]; then
    kill "$SERVER" 2>/dev/null || true
    wait "$SERVER" 2>/dev/null || true
    SERVER=""
  fi
}
trap stop_server EXIT
serve() {
  local log="$G/$OUT/serve_${1//\//_}.log"
  "$V/bin/vllm" serve "$1" --port "$PORT" --max-model-len 8192 --gpu-memory-utilization 0.90 \
      --trust-remote-code --seed 0 > "$log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1 360); do
    curl -sf "localhost:$PORT/health" > /dev/null && return 0
    kill -0 "$SERVER" 2>/dev/null || { tail -40 "$log"; return 1; }
    sleep 10
  done
  return 1
}
verify() { PYTHONPATH=src uv run python -m sightline.m2a.verify "$@" \
    --base-url "http://localhost:$PORT/v1" --sample "$SAMPLE" --sample-seed "$SAMPLE_SEED" --timeout 900; }

for m in $MODELS; do
  echo "=== $m  $(date)"
  serve "$m" || { echo "!!! $m did not start, continuing with the next model"; stop_server; continue; }
  verify judge --claims "$C/claims.jsonl" --planted "$C/planted.jsonl" --models "$m" --workers 32 \
      --out "$G/$OUT/verdicts.jsonl" || echo "!!! $m: some claims are unjudged (rerun to retry)"
  if [ "$m" = "$BLIND" ]; then
    verify blind --claims "$C/claims.jsonl" --model "$m" --out "$G/$OUT/blind.jsonl" || echo "!!! blind run incomplete"
  fi
  stop_server
  hf buckets sync "$G/$OUT" "$B/m2a_grounding/$OUT" --quiet
done

# 5. What produced these verdicts.
"$V/bin/python" - "$G/$OUT/run.json" $MODELS <<'PY'
import json, subprocess, sys
import vllm, transformers
from huggingface_hub import model_info
out, models = sys.argv[1], sys.argv[2:]
json.dump({
    "sightline_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "vllm": vllm.__version__, "transformers": transformers.__version__,
    "models": {m: model_info(m).sha for m in models},
}, open(out, "w"), indent=2)
PY
hf buckets sync "$G/$OUT" "$B/m2a_grounding/$OUT" --quiet
echo "done $(date)"
