#!/usr/bin/env bash
# From-scratch walking on the stair set and rough ground (docs/design/scratch-plan.md section 6).
# Continues the flat clock-arm policy (data/outputs/scratch/clock_3.pt) in Rsp-ScratchMixed-v1.
#
#   rl/scripts/scratch_stairs.sh <round name> <start checkpoint> [iterations, default 1500] [env assignments...]
#   e.g. rl/scripts/scratch_stairs.sh r1 data/outputs/scratch_stairs/start.pt 1500
#        rl/scripts/scratch_stairs.sh r2 data/outputs/scratch_stairs/r1.pt 1500 RSP_RISER=0.030,0.070
#
# start.pt = clock_3.pt with the 405 front-map inputs added and noise std 0.10 (expand_obs.py).
# After training: flat commands (128 robots), the 16 / 36 / 56 mm set with the camera view and
# without the map (512 robots, seed 7). Output: data/outputs/scratch_stairs/.
cd "$(dirname "$0")/../.."
NAME="$1"; START="$2"; IT="${3:-1500}"; shift 3 2>/dev/null || shift $#
TRAIN_ENV=("$@")   # the run's own conditions: the evaluations below use them too (12/05: before, ev() saw only
                   # its own arguments, so r1n's stair checks ran without RSP_OBS_CMD / delay / servo model)
OUT=data/outputs/scratch_stairs
C=/home/dev/rospider
LOGS=data/logs/rsl_rl/rsp_scratch_mixed_v1
mkdir -p $OUT
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
[ -f $OUT/$NAME.done ] && exit 0
[ -f "$START" ] || { say "$NAME: no start checkpoint $START"; exit 1; }
COMMON="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_SCAN_X0=0.42 RSP_WEIGHTS= RSP_SERVO_RAMP=1"
CAM="RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3"
TRAIN="RSP_RISER=0.010,0.060 RSP_V4_MIX=0.40,0.10,0.15,0.05,0.30 RS_SET_LO=0.056 RS_SET_HI=0.056 RSP_SCAN_DROP=0.2 RSP_SCAN_BLACKOUT=0.2 $CAM RSP_ACT_DELAY=1 RSP_BODY_W=-15.0"
if [ ! -f $OUT/$NAME.pt ]; then
  ws=$LOGS/ws_$NAME; mkdir -p $ws; cp "$START" $ws/model_0.pt
  say "$NAME: train $IT iterations from $START $*"
  # shellcheck disable=SC2086
  env $COMMON $TRAIN "$@" ./rospider rl rl/scripts/train.py --task Rsp-ScratchMixed-v1 --headless --num_envs 2048 \
    --max_iterations "$IT" --seed 1 --resume --load_run "$(basename $ws)" --checkpoint model_0.pt \
    agent.algorithm.learning_rate=1e-5 > $OUT/train_$NAME.log 2>&1
  run=$(ls -1dt $LOGS/*/ | grep -v '/ws_' | head -1)
  new=$(ls -1 "$run"model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  [ -f "$new" ] || { say "$NAME: training failed, see train_$NAME.log"; exit 1; }
  cp "$new" $OUT/$NAME.pt
  say "$NAME: $(grep -aoE 'Mean action noise std: *[0-9.]+' $OUT/train_$NAME.log | tail -1), from $new"
fi
if [ "${NOEVAL:-0}" = 1 ]; then say "$NAME: NOEVAL=1, no evaluations (tools/robust_check.sh)"; touch $OUT/$NAME.done; exit 0; fi
for mode in "" "--more"; do
  # shellcheck disable=SC2086
  env $COMMON RSP_SCAN_DROP=0.1 "${TRAIN_ENV[@]}" ./rospider rl rl/scripts/eval_flat.py --ckpt $C/$OUT/$NAME.pt --task Rsp-ScratchFlatV-v1 \
    --per 128 $mode > $OUT/flat${mode#-}_$NAME.log 2>&1
  grep -a -A 18 '^command ' $OUT/flat${mode#-}_$NAME.log > $OUT/flat${mode#-}_$NAME.txt
done
ev() {  # label lo hi rows env...
  local label="$1" lo="$2" hi="$3" rows="$4"; shift 4
  # shellcheck disable=SC2086
  env $COMMON RSP_SCAN_DROP=0.1 "${TRAIN_ENV[@]}" "$@" ./rospider rl rl/scripts/eval_terrain.py --ckpt $C/$OUT/$NAME.pt --task Rsp-ScratchMixed-v1-Play \
    --kind set --lo "$lo" --hi "$hi" --rows "$rows" --per_level 512 > $OUT/set_${label}_$NAME.log 2>&1
  grep -a '^RESULT' $OUT/set_${label}_$NAME.log | sed "s/^/$label /" >> $OUT/set_$NAME.txt
}
: > $OUT/set_$NAME.txt
ev camera 0.016 0.056 3 $CAM
ev blind  0.016 0.056 3 RSP_SCAN_BLACKOUT=1
say "$NAME: $(grep -oE '^[a-z]+|value=[0-9.]+|pass=[0-9.]+' $OUT/set_$NAME.txt | paste -sd' ')"
touch $OUT/$NAME.done
