#!/usr/bin/env bash
# M2a training on the RTX PRO 6000 (DECISIONS/0083). Run from a folder of its own:
#
#   hf buckets cp hf://buckets/keypa/sightline-runs/rtx/train.sh . && STAGE=smoke bash train.sh
#
# Needs uv, git, an NVIDIA driver and `hf auth login` done once. It updates itself
# from the bucket, checks out sightline, stages the cap-3 training images (SHA-256
# checked) and runs one stage. Run records, metrics and the projector go to
# hf://buckets/keypa/sightline-runs/m2a_train/ after the stage, and every 10 minutes
# while it runs. Long stages belong in tmux or screen, so a closed terminal does not
# stop them.
#
#   STAGE=smoke          probe on 64 conversations: tower fetch, cache, step time
#   STAGE=sweep          the 0083 LR sweep, 200 steps per LR
#   STAGE=train LR=3e-5  the full run at the chosen LR; resumes from the bucket's checkpoint
#   STAGE=g2 [SEED=0] [G2_LIMIT=24]  G2 on BLINK (DECISIONS/0086); G2_LIMIT is a smoke run
#   STAGE=indist [SEED=0]             the 0088 check on the test split's count and colour turns
#   STAGE=diag                        the 0090 overfit (32 conversations) and its diagnostics
set -euo pipefail
B=hf://buckets/keypa/sightline-runs

# 1. Update this script from the bucket, and rerun the new copy if it changed.
mkdir -p rtx
hf buckets sync "$B/rtx" rtx --quiet
if [ -z "${TRAIN_UPDATED:-}" ] && ! cmp -s "$0" rtx/train.sh; then
  echo "train.sh changed in the bucket: running the new copy"
  TRAIN_UPDATED=1 exec bash rtx/train.sh "$@"
fi
# Settings are read only after the update (the lesson of 0078 and 0080).
STAGE="${STAGE:?set STAGE=smoke, sweep, train, g2, indist or diag}"
BRANCH="${BRANCH:-phase7-m2a}"
CONFIG=configs/m2a_qwen3-4b_k26.json
OUT="$B/m2a_train"
case "$STAGE" in
  smoke) ARGS=(--mode probe --set data.limit=64) ;;
  sweep) ARGS=(--mode sweep --set training.max_steps=200) ;;
  g2) ARGS=(--set "training.seed=${SEED:-0}") ;;
  diag) ARGS=(--set run_name=m2a_overfit32 --set data.limit=32 --set training.lr=3e-5
              --set training.max_steps=500 --set training.save_every=500) ;;
  indist) ARGS=(--set "training.seed=${SEED:-0}" --instrument coco_test) ;;
  train) ARGS=(--set "training.lr=${LR:?set LR to the LR the sweep chose, recorded in 0084}") ;;
  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac

# 2. The code: sightline at $BRANCH, with the project's own venv.
[ -d sightline ] || git clone -q https://github.com/keypaa/sightline.git
git -C sightline fetch -q origin
git -C sightline checkout -q "$BRANCH"
git -C sightline pull -q --ff-only origin "$BRANCH"
cd sightline
unset VIRTUAL_ENV
uv sync -q --group m2a
echo "stage $STAGE, commit $(git rev-parse --short HEAD), output $OUT"

# 3. The cap-3 corpus and its training images (each checked against its SHA-256).
mkdir -p experiments/m2a_iter20k experiments/m2a artifacts/m2a
for s in train val test; do
  hf buckets cp "$B/m2a_iter20k/split_${s}_cap3.jsonl" "experiments/m2a_iter20k/split_${s}_cap3.jsonl"
done
case "$STAGE" in g2) MANIFEST=val ;; indist) MANIFEST=test ;; *) MANIFEST=train ;; esac
PYTHONPATH=src uv run python tools/build_m2a.py stage-images \
    --manifest "experiments/m2a_iter20k/split_${MANIFEST}_cap3.jsonl" --workers 32

# 4. Run the stage, syncing to the bucket as it goes and once more at the end.
push() {
  hf buckets sync experiments/m2a "$OUT/experiments" --quiet || true
  hf buckets sync artifacts/m2a "$OUT/artifacts" --quiet || true
  if [ "$STAGE" = diag ]; then
    mkdir -p experiments/m2a_overfit32 artifacts/m2a_overfit32
    hf buckets sync experiments/m2a_overfit32 "$OUT/overfit32/experiments" --quiet || true
    hf buckets sync artifacts/m2a_overfit32 "$OUT/overfit32/artifacts" --quiet || true
  fi
}
if [ "$STAGE" = train ] || [ "$STAGE" = g2 ] || [ "$STAGE" = indist ]; then
  hf buckets sync "$OUT/artifacts" artifacts/m2a --quiet || true   # an earlier checkpoint
fi
if [ "$STAGE" = diag ]; then
  mkdir -p artifacts/m2a_overfit32
  hf buckets sync "$OUT/overfit32/artifacts" artifacts/m2a_overfit32 --quiet || true
fi
if [ "$STAGE" = train ]; then
  if [ -f artifacts/m2a/seed0/projector.pt ]; then ARGS=(--mode resume "${ARGS[@]}"); else ARGS=(--mode train "${ARGS[@]}"); fi
fi
( while sleep 600; do push; done ) &
PUSHER=$!
trap 'kill $PUSHER 2>/dev/null || true' EXIT
LOG="experiments/m2a/logs/${STAGE}_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "$(dirname "$LOG")"
STATUS=0
echo "=== ${STAGE} ${ARGS[*]}  $(date)"
if [ "$STAGE" = diag ]; then
  if [ ! -f artifacts/m2a_overfit32/seed0/projector.pt ]; then
    PYTHONPATH=src uv run python tools/train.py "$CONFIG" --mode train "${ARGS[@]}" 2>&1 | tee "$LOG" || STATUS=$?
    push
  fi
  [ "$STATUS" = 0 ] && { PYTHONPATH=src uv run python tools/diagnose_overfit.py "$CONFIG" "${ARGS[@]}" 2>&1 | tee -a "$LOG" || STATUS=$?; }
elif [ "$STAGE" = g2 ] || [ "$STAGE" = indist ]; then
  PYTHONPATH=src uv run python tools/g2_blink.py "$CONFIG" "${ARGS[@]}" ${G2_LIMIT:+--limit "$G2_LIMIT"} 2>&1 | tee "$LOG" || STATUS=$?
else
  PYTHONPATH=src uv run python tools/train.py "$CONFIG" "${ARGS[@]}" 2>&1 | tee "$LOG" || STATUS=$?
fi
push
echo "done $(date), exit $STATUS"
exit "$STATUS"
