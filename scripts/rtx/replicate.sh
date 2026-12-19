#!/usr/bin/env bash
# The replication of the owner's graft on the RTX PRO 6000 (DECISIONS/0096). Run from a
# folder of its own, in tmux or screen:
#
#   hf buckets cp hf://buckets/keypa/sightline-runs/rtx/replicate.sh . && STAGE=init bash replicate.sh
#
# Needs uv, git, an NVIDIA driver and `hf auth login` done once. It updates itself from
# the bucket, checks out sightline at $BRANCH and runs one stage. Outputs go to
# hf://buckets/keypa/sightline-runs/replicate/ after the stage, and every 10 minutes
# while it runs.
#
#   STAGE=init    the token-alignment init (gate 1, record 0097): 2.2 GB of Kimi's
#                 embeddings by range request, the fit, the fold; to replicate/init/
#   STAGE=data    COCO-Caption val (13 shards, ~6.5 GB) and the 5 demo images, on the box only
#   STAGE=smoke   20 probe steps on 8 training images: online tower, ragged batches, step time
#   STAGE=train   1,500 steps; resumes from the bucket's checkpoint
#   STAGE=eval    gate 2 (record 0098): held-out image dependence, the reported set, demo captions
set -euo pipefail
B=hf://buckets/keypa/sightline-runs
OUT="$B/replicate"

# 1. Update this script from the bucket, and rerun the new copy if it changed.
mkdir -p rtx
hf buckets sync "$B/rtx" rtx --quiet
if [ -z "${REPLICATE_UPDATED:-}" ] && ! cmp -s "$0" rtx/replicate.sh; then
  echo "replicate.sh changed in the bucket: running the new copy"
  REPLICATE_UPDATED=1 exec bash rtx/replicate.sh "$@"
fi
STAGE="${STAGE:?set STAGE=init, data, smoke, train or eval}"
BRANCH="${BRANCH:-phase9-replicate}"
CONFIG=configs/replicate_qwen3-8b_k26.json
RUN=replicate
case "$STAGE" in init|data|smoke|train|eval) ;; *) echo "unknown STAGE=$STAGE"; exit 1 ;; esac

# 2. The code: sightline at $BRANCH, with the project's own venv.
[ -d sightline ] || git clone -q https://github.com/keypaa/sightline.git
git -C sightline fetch -q origin
git -C sightline checkout -q "$BRANCH"
git -C sightline pull -q --ff-only origin "$BRANCH"
cd sightline
unset VIRTUAL_ENV
uv sync -q --group m2a
echo "stage $STAGE, commit $(git rev-parse --short HEAD), output $OUT"
mkdir -p "experiments/$RUN" "artifacts/$RUN/init"
push() {
  hf buckets sync "experiments/$RUN" "$OUT/experiments" --quiet || true
  hf buckets sync "artifacts/$RUN" "$OUT/artifacts" --quiet || true
}
LOG="experiments/$RUN/logs/${STAGE}_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "$(dirname "$LOG")"
run() { PYTHONPATH=src uv run python "$@" 2>&1 | tee -a "$LOG"; }

# 3. The stage. Everything but init needs the data; train, smoke and eval need the init.
if [ "$STAGE" = init ]; then
  STATUS=0
  run tools/build_alignment_init.py "$CONFIG" --out "artifacts/$RUN/init" || STATUS=$?
  push
  exit "$STATUS"
fi
run tools/build_coco_captions.py --out artifacts/coco_captions
[ "$STAGE" = data ] && exit 0
hf buckets sync "$OUT/artifacts" "artifacts/$RUN" --quiet || true
[ -f "artifacts/$RUN/init/init.safetensors" ] || { echo "no init in the bucket: run STAGE=init first"; exit 1; }
ARGS=(--set "run_name=$RUN")
case "$STAGE" in
  smoke) ARGS+=(--mode probe --set data.limit=8) ;;
  train) if [ -f "artifacts/$RUN/seed0/projector.pt" ]; then ARGS+=(--mode resume); else ARGS+=(--mode train); fi ;;
esac
( while sleep 600; do push; done ) &
PUSHER=$!
trap 'kill $PUSHER 2>/dev/null || true' EXIT
STATUS=0
echo "=== ${STAGE} ${ARGS[*]}  $(date)" | tee -a "$LOG"
if [ "$STAGE" = eval ]; then
  run tools/image_dependence.py "$CONFIG" "${ARGS[@]}" || STATUS=$?
else
  run tools/train.py "$CONFIG" "${ARGS[@]}" || STATUS=$?
fi
push
echo "done $(date), exit $STATUS"
exit "$STATUS"
