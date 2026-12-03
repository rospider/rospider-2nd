#!/usr/bin/env bash
# Building stairs (riser up to 180 mm, tread 260-300 mm), rough and flat ground in one policy:
# Rsp-ScratchHouse-v1 (walk_scratch.py, docs/design/scratch-plan.md section 9).
#
#   rl/scripts/scratch_house.sh <round name> <start checkpoint> [iterations, default 2000] [envs, default 2048] [env assignments...]
#   e.g. rl/scripts/scratch_house.sh h1 data/outputs/scratch_stairs/r1_n010.pt 2000
#        rl/scripts/scratch_house.sh h2 data/outputs/scratch_house/h1.pt 2000 2048 RSP_HOUSE_RISER=0.06,0.18
#
# The start checkpoint has to be a stair policy (730 inputs: 325 + the 405 front-map inputs).
# Servo conditions are v2's, measured on the robot on 11/17: 18 Hz, speed 3.0-3.6 rad/s, the
# target 0-2 ticks late, commanded joints in the observation. The map comes through the depth
# camera's field of view; 20 % of the cells drop out, no blind episodes (the blind line of work
# stopped on 11/21).
# LR=1e-4 in the environment of the script changes the learning rate (default 1e-5, fixed).
# After training: building stairs up and down per riser height (eval_terrain.py --kind up / down),
# the curriculum level per terrain kind is in train_<name>.log
# (Curriculum/terrain_levels); the flat commands are evaluated. Output: data/outputs/scratch_house/.
cd "$(dirname "$0")/../.."
NAME="$1"; START="$2"; IT="${3:-2000}"; ENVS="${4:-2048}"; shift 4 2>/dev/null || shift $#
OUT=data/outputs/scratch_house
C=/home/dev/rospider
LOGS=data/logs/rsl_rl/rsp_scratch_house_v1
mkdir -p $OUT
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
[ -f "$START" ] || { say "$NAME: no start checkpoint $START"; exit 1; }
COMMON="RSP_MODEL=rospider_walk RSP_WEIGHTS= RSP_DECIMATION=11 RSP_SERVO_RAMP=1 RSP_ACT_DELAY=2 RSP_SERVO_VEL=3.0,3.6 RSP_OBS_CMD=1 RSP_CLOCK=1 RSP_SCAN_X0=0.42"
CAM="RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3"
TRAIN="RSP_SCAN_DROP=0.2 RSP_SCAN_BLACKOUT=0 $CAM RSP_BODY_W=-15.0"
if [ ! -f $OUT/$NAME.pt ]; then
  ws=$LOGS/ws_$NAME; mkdir -p $ws; cp "$START" $ws/model_0.pt
  say "$NAME: train $IT iterations, $ENVS robots, from $START $*"
  # shellcheck disable=SC2086
  env $COMMON $TRAIN "$@" ./rospider rl rl/scripts/train.py --task Rsp-ScratchHouse-v1 --headless --num_envs "$ENVS" \
    --max_iterations "$IT" --seed 1 --resume --load_run "$(basename $ws)" --checkpoint model_0.pt \
    agent.algorithm.learning_rate="${LR:-1e-5}" > $OUT/train_$NAME.log 2>&1
  # only a run directory made by this training counts (11/22: a failed start took the previous round's model)
  run=$(find $LOGS -mindepth 1 -maxdepth 1 -type d ! -name 'ws_*' -newer $ws/model_0.pt | sort | tail -1)/
  new=$(ls -1 "$run"model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  [ -f "$new" ] || { say "$NAME: training failed, see train_$NAME.log"; exit 1; }
  cp "$new" $OUT/$NAME.pt
  say "$NAME: $(grep -aoE 'Mean action noise std: *[0-9.]+' $OUT/train_$NAME.log | tail -1), $(grep -aoE 'Curriculum/terrain_levels: *[0-9.]+' $OUT/train_$NAME.log | tail -1), from $new"
fi
# QUICK=1 (30-minute reward rounds, 11/22): only the climb, risers 8-16 cm, then stop.
# QUICK_KIND=flight_up QUICK_ARGS="--variants 4 --yaw0 0.3" evaluates on the varied flights.
# STD_ENV / STD_SPEED replace the second evaluation's settings (blind rounds: both at 0.5 Hz, without and with the map).
# EVAL_ENV="RSP_CLOCK_HZ=0.5,0.5" = assignments for the evaluation only; EVAL_SPEED = its command [m/s].
if [ -n "$QUICK" ]; then
  # twice: at the slow clock (EVAL_ENV, EVAL_SPEED) and at the 1 Hz clock with 0.15 m/s
  for q in slow std; do
    if [ $q = slow ]; then ee="$EVAL_ENV"; sp="${EVAL_SPEED:-0.15}"; else ee="${STD_ENV:-RSP_CLOCK_HZ=1.0,1.0}"; sp="${STD_SPEED:-0.15}"; fi
    # shellcheck disable=SC2086
    env $COMMON RSP_SCAN_DROP=0.1 $CAM "$@" $ee timeout 900 ./rospider rl rl/scripts/eval_terrain.py --ckpt $C/$OUT/$NAME.pt \
      --task Rsp-ScratchHouse-v1-Play --kind "${QUICK_KIND:-up}" $QUICK_ARGS --lo "${QUICK_LO:-0.08}" --hi "${QUICK_HI:-0.16}" --rows 5 --per_level 96 --tread 0.28 \
      --speed "$sp" > $OUT/quick_${q}_$NAME.log 2>&1
    grep -a '^RESULT\|^CLEAR' $OUT/quick_${q}_$NAME.log > $OUT/quick_${q}_$NAME.txt
    say "$NAME quick ($ee speed $sp): $(grep -oE 'value=[0-9.]+|pass=[0-9.]+|reached=[0-9.]+|fwd_m=[0-9.]+|body_touch_share=[0-9.]+' $OUT/quick_${q}_$NAME.txt | paste -sd' ')"
  done
  exit 0
fi
for mode in "" "--more"; do
  # shellcheck disable=SC2086
  env $COMMON RSP_SCAN_DROP=0.1 $CAM "$@" ./rospider rl rl/scripts/eval_flat.py --ckpt $C/$OUT/$NAME.pt --task Rsp-ScratchFlatV-v1 \
    --per 128 $mode > $OUT/flat${mode#-}_$NAME.log 2>&1
  grep -a -A 18 '^command ' $OUT/flat${mode#-}_$NAME.log > $OUT/flat${mode#-}_$NAME.txt
done
# building stairs, up and down, pass rate per riser height (tread 0.28 m, 96 robots per height)
: > $OUT/stairs_$NAME.txt
for k in up down; do
  # shellcheck disable=SC2086
  env $COMMON RSP_SCAN_DROP=0.1 $CAM "$@" timeout 1500 ./rospider rl rl/scripts/eval_terrain.py --ckpt $C/$OUT/$NAME.pt \
    --task Rsp-ScratchHouse-v1-Play --kind $k --lo 0.02 --hi 0.18 --rows 9 --per_level 96 --tread 0.28 > $OUT/stairs_${k}_$NAME.log 2>&1
  grep -a '^RESULT' $OUT/stairs_${k}_$NAME.log >> $OUT/stairs_$NAME.txt
done
say "$NAME: $(grep -oE 'kind=[a-z]+|value=[0-9.]+|pass=[0-9.]+' $OUT/stairs_$NAME.txt | paste -sd' ')"
say "$NAME done"
