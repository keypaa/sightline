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
#
# RUNG=1..6 runs a rung of the 0100 ladder instead of the replication (RUNG=0, the default).
# Each rung keeps every change above it; outputs go to ladder/r$RUNG/.
#   1 Qwen3-4B with its own init (STAGE=init RUNG=1 builds it, to ladder/init_qwen3-4b/)
#   2 letterbox 448   3 the reader's template   4 M2a's optimiser   5 random init   6 mlp2
#
# STAGE=crosseval (record 0108): rung 6's projector and M2a's m2a_fmt (rung 7), both under
# rung 6's config, scored on M2a's val_cap3 Q&A set and on the caption set; to crosseval/.
# STAGE=crossindist (record 0110): the same two projectors on 0088's format-free check, the
# test split's count and colour turns scored by likelihood over fixed answers; to crosseval/.
# PROJ names the projectors both stages score: m2a_fmt r6 by default, capqa once trained.
# STAGE=capqa (record 0112): rung 6 continued on M2a's Q&A data, m2a_fmt's run from rung 6's
# weights; resumes from the bucket's checkpoint; to capqa/.
# STAGE=g2 (records 0086, 0114): G2 on BLINK's six single-image val tasks for each projector in
# PROJ; exits 0 only when every one passes; to crosseval/.
# SEED=0..2 (record 0114) picks the seed of every stage: training, the stage-1 projector capqa
# starts from, and the projectors the evals score (m2a_fmt has seed 0 only).
set -euo pipefail
B=hf://buckets/keypa/sightline-runs

# 1. Update this script from the bucket, and rerun the new copy if it changed.
mkdir -p rtx
hf buckets sync "$B/rtx" rtx --quiet
if [ -z "${REPLICATE_UPDATED:-}" ] && ! cmp -s "$0" rtx/replicate.sh; then
  echo "replicate.sh changed in the bucket: running the new copy"
  REPLICATE_UPDATED=1 exec bash rtx/replicate.sh "$@"
fi
STAGE="${STAGE:?set STAGE=init, data, smoke, train, eval, crosseval, crossindist, g2 or capqa}"
SEED="${SEED:-0}"
case "$SEED" in 0|1|2) ;; *) echo "SEED must be 0, 1 or 2"; exit 1 ;; esac
BRANCH="${BRANCH:-phase9-replicate}"
CONFIG=configs/replicate_qwen3-8b_k26.json
RUNG="${RUNG:-0}"
case "$STAGE" in crosseval|crossindist|g2|capqa) RUNG=6 ;; esac
PROJ="${PROJ:-m2a_fmt r6}"
INIT=replicate/init
case "$STAGE" in init|data|smoke|train|eval|crosseval|crossindist|g2|capqa) ;; *) echo "unknown STAGE=$STAGE"; exit 1 ;; esac
# The 0100 ladder: rung k adds its change to every rung above it.
LADDER=(--set "training.seed=$SEED")
[ "$RUNG" -ge 1 ] && { INIT=init_qwen3-4b; LADDER+=(--set reader.model_id=Qwen/Qwen3-4B
  --set reader.revision=1cfa9a7208912126459214e8b04321603b3df60c
  --set reader.local_dir=artifacts/models/Qwen3-4B
  --set projector.init_file=artifacts/init_qwen3-4b/init.safetensors); }
[ "$RUNG" -ge 2 ] && LADDER+=(--set tower.canvas=448 --set tower.in_patch_limit=null)
[ "$RUNG" -ge 3 ] && LADDER+=(--set reader.prompt_format=template
  --set 'reader.chat_template_kwargs={"enable_thinking":false}'
  --set 'reader.chat_template_sha256={"tokenizer_sha256":"d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101","rendered_sha256":"1d91a8fec65d03716b986d047a50d68711028dd97f742f687ef69bee7379c454"}')
[ "$RUNG" -ge 4 ] && LADDER+=(--set training.lr=1e-4 --set training.micro_batch=8
  --set training.global_batch=32 --set training.warmup_steps=50 --set training.weight_decay=0.1
  --set training.schedule_steps=null --set training.min_lr_ratio=0.0 --set training.autocast=bfloat16)
[ "$RUNG" -ge 5 ] && LADDER+=(--set projector.init_file=null)
[ "$RUNG" -ge 6 ] && LADDER+=(--set projector.name=mlp2 --set projector.calibrate_output_scale=true)
if [ "$RUNG" = 0 ]; then RUN=replicate; OUT="$B/replicate"; else RUN="ladder_r$RUNG"; OUT="$B/ladder/r$RUNG"; fi
case "$STAGE" in crosseval|crossindist|g2) RUN=crosseval; OUT="$B/crosseval" ;; esac
[ "$STAGE" = capqa ] && { RUN=capqa; OUT="$B/capqa"; LADDER+=(--set data.name=m2a_coco
  --set data.root=experiments/m2a_iter20k --set data.split=train_cap3
  --set projector.start_from=artifacts/crosseval_r6/seed$SEED/projector.pt
  --set projector.calibrate_output_scale=false); }
# Where each scored projector lives in the bucket.
source_of() {
  case "$1" in
    r6) echo "$B/ladder/r6/artifacts/seed$SEED/projector.pt" ;;
    m2a_fmt) [ "$SEED" = 0 ] || { echo "m2a_fmt has seed 0 only" >&2; return 1; }
             echo "$B/m2a_train/m2a_fmt/artifacts/seed0/projector.pt" ;;
    capqa) echo "$B/capqa/artifacts/seed$SEED/projector.pt" ;;
    *) echo "unknown projector $1" >&2; return 1 ;;
  esac
}

# 2. The code: sightline at $BRANCH, with the project's own venv.
[ -d sightline ] || git clone -q https://github.com/keypaa/sightline.git
git -C sightline fetch -q origin
git -C sightline checkout -q "$BRANCH"
git -C sightline pull -q --ff-only origin "$BRANCH"
cd sightline
unset VIRTUAL_ENV
uv sync -q --group m2a
echo "stage $STAGE, commit $(git rev-parse --short HEAD), output $OUT"
mkdir -p "experiments/$RUN" "artifacts/$RUN"
push() {
  hf buckets sync "experiments/$RUN" "$OUT/experiments" --quiet || true
  hf buckets sync "artifacts/$RUN" "$OUT/artifacts" --quiet || true
}
LOG="experiments/$RUN/logs/${STAGE}_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "$(dirname "$LOG")"
run() { PYTHONPATH=src uv run python "$@" 2>&1 | tee -a "$LOG"; }

# 3. The stage. Everything but init needs the data; train, smoke and eval need the init.
if [ "$STAGE" = init ]; then
  [ "$RUNG" -le 1 ] || { echo "STAGE=init is for RUNG=0 or 1"; exit 1; }
  STATUS=0
  [ "$RUNG" = 0 ] && DEST="artifacts/$RUN/init" || DEST=artifacts/init_qwen3-4b
  run tools/build_alignment_init.py "$CONFIG" "${LADDER[@]}" --out "$DEST" || STATUS=$?
  push
  [ "$RUNG" = 1 ] && { hf buckets sync "$DEST" "$B/ladder/init_qwen3-4b" --quiet || STATUS=1; }
  exit "$STATUS"
fi
run tools/build_coco_captions.py --out artifacts/coco_captions
[ "$STAGE" = data ] && exit 0
if [ "$RUN" = crosseval ]; then
  # M2a's split and its images (each checked against its SHA-256), and both projectors.
  [ "$STAGE" = crossindist ] && SPLIT=test_cap3 || SPLIT=val_cap3
  mkdir -p experiments/m2a_iter20k
  hf buckets cp "$B/m2a_iter20k/split_$SPLIT.jsonl" "experiments/m2a_iter20k/split_$SPLIT.jsonl"
  run tools/build_m2a.py stage-images --manifest "experiments/m2a_iter20k/split_$SPLIT.jsonl" --workers 32
  for p in $PROJ; do
    mkdir -p "artifacts/crosseval_$p/seed$SEED"
    src=$(source_of "$p")   # an assignment, so set -e stops on an unknown projector or seed
    hf buckets cp "$src" "artifacts/crosseval_$p/seed$SEED/projector.pt"
  done
  QA=(--set data.root=experiments/m2a_iter20k --set data.images_dir=artifacts/m2a_images)
  STATUS=0
  for p in $PROJ; do
    r="crosseval_$p"
    echo "=== $STAGE $r  $(date)" | tee -a "$LOG"
    if [ "$STAGE" = crossindist ]; then   # coco_test has no pass flag, so it always exits 1
      run tools/g2_blink.py "$CONFIG" "${LADDER[@]}" --set "run_name=$r" "${QA[@]}" \
          --instrument coco_test || true
    elif [ "$STAGE" = g2 ]; then        # 0086: exits 0 only on a pass
      run tools/g2_blink.py "$CONFIG" "${LADDER[@]}" --set "run_name=$r" "${QA[@]}" || STATUS=$?
    else
      run tools/qa_dependence.py "$CONFIG" "${LADDER[@]}" --set "run_name=$r" "${QA[@]}" || STATUS=$?
    fi
  done
  for p in $PROJ; do   # the caption set; rung 6's was scored in 0107
    [ "$STAGE" = crosseval ] && [ "$p" != r6 ] || continue
    echo "=== captions crosseval_$p  $(date)" | tee -a "$LOG"
    run tools/image_dependence.py "$CONFIG" "${LADDER[@]}" --set "run_name=crosseval_$p" \
        || echo "crosseval_$p does not keep vision on captions (exit $?): read with its record"
  done
  for r in crosseval $(printf 'crosseval_%s ' $PROJ); do
    [ -d "experiments/$r" ] && { hf buckets sync "experiments/$r" "$OUT/$r" --quiet || STATUS=1; }
  done
  echo "done $(date), exit $STATUS"
  exit "$STATUS"
fi
if [ "$STAGE" = capqa ]; then
  # Stage 2's data (each image checked against its SHA-256) and stage 1's projector.
  mkdir -p experiments/m2a_iter20k "artifacts/crosseval_r6/seed$SEED"
  hf buckets cp "$B/m2a_iter20k/split_train_cap3.jsonl" experiments/m2a_iter20k/split_train_cap3.jsonl
  run tools/build_m2a.py stage-images --manifest experiments/m2a_iter20k/split_train_cap3.jsonl --workers 32
  src=$(source_of r6)
  hf buckets cp "$src" "artifacts/crosseval_r6/seed$SEED/projector.pt"
  df -h . | tee -a "$LOG"   # the feature cache needs about 37 GB (0112)
fi
hf buckets sync "$OUT/artifacts" "artifacts/$RUN" --quiet || true   # an earlier checkpoint
hf buckets sync "$B/replicate/artifacts/init" artifacts/replicate/init --quiet || true
[ "$RUNG" -ge 1 ] && { hf buckets sync "$B/ladder/init_qwen3-4b" artifacts/init_qwen3-4b --quiet || true; }
if [ "$RUNG" -lt 5 ] && [ ! -f "artifacts/$INIT/init.safetensors" ]; then
  echo "no init artifacts/$INIT in the bucket: run STAGE=init RUNG=$RUNG first"; exit 1
fi
ARGS=(--set "run_name=$RUN" "${LADDER[@]}")
case "$STAGE" in
  smoke) ARGS+=(--mode probe --set data.limit=8) ;;
  train|capqa) if [ -f "artifacts/$RUN/seed$SEED/projector.pt" ]; then ARGS+=(--mode resume); else ARGS+=(--mode train); fi ;;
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
