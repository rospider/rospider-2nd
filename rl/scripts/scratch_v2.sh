#!/usr/bin/env bash
# Rsp-Scratch-v2 (docs/design/scratch-plan.md 8): the flat from-scratch policy continued with the
# servo as measured on the robot (speed 3.0-3.6 rad/s, target 0-2 ticks late, commanded joints in
# the observation). The settings are the task's defaults (walk_scratch.py V2_DEFAULTS).
#
#   rl/scripts/scratch_v2.sh [iterations, default 1000] [start checkpoint, default scratch/clock_3.pt] [name, default a1]
#
# 1. the start policy evaluated under v2 (how much the old policy loses with the real servo)
# 2. action noise back to 0.10, train
# 3. the result evaluated under v2 (both command sets, 128 robots), exported, and the runner
#    compared with the simulator (commanded joints)
# TRAIN_ENV="RSP_CLOCK_HZ=0.7,1.3" sets variables for the training run only (the evaluation and the
# runner comparison stay at the fixed 1 Hz clock, which is what the runner does by default).
# Output: data/outputs/scratch_v2/.
cd "$(dirname "$0")/../.."
IT="${1:-1000}"
START="${2:-data/outputs/scratch/clock_3.pt}"
N="${3:-a1}"
OUT=data/outputs/scratch_v2
C=/home/dev/rospider
LOGS=data/logs/rsl_rl/rsp_scratch_v2
mkdir -p $OUT
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
RUN="env RSP_MODEL=rospider_walk RSP_WEIGHTS= ./rospider rl"
evals() {  # name, checkpoint (host path)
  for mode in "" "--more"; do
    # shellcheck disable=SC2086
    $RUN rl/scripts/eval_flat.py --ckpt $C/$2 --task Rsp-Scratch-v2 --per 128 $mode > $OUT/flat${mode#-}_$1.log 2>&1
    grep -a -A 18 '^command ' $OUT/flat${mode#-}_$1.log > $OUT/flat${mode#-}_$1.txt
  done
}
[ -f "$START" ] || { say "no start checkpoint $START"; exit 1; }
[ -f $OUT/flat_start_$N.txt ] || { say "$N: start policy under v2: $START"; evals start_$N "$START"; }
if [ ! -f $OUT/$N.pt ]; then
  ws=$LOGS/ws_$N; mkdir -p $ws
  $RUN rl/scripts/set_noise.py $C/$START $C/$ws/model_0.pt 0.1 >> $OUT/log.txt 2>&1
  [ -f $ws/model_0.pt ] || { say "set_noise failed"; exit 1; }
  say "$N: train $IT iterations from $START, noise 0.10 ${TRAIN_ENV:-}"
  # shellcheck disable=SC2086
  env ${TRAIN_ENV:-} $RUN rl/scripts/train.py --task Rsp-Scratch-v2 --headless --num_envs 2048 --max_iterations "$IT" --seed 1 \
    --resume --load_run ws_$N --checkpoint model_0.pt > $OUT/train_$N.log 2>&1
  run=$(ls -1dt $LOGS/*/ | grep -v '/ws_' | head -1)
  new=$(ls -1 "$run"model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  [ -f "$new" ] || { say "$N: training failed, see train_$N.log"; exit 1; }
  cp "$new" $OUT/$N.pt
  say "$N: $(grep -aoE 'Mean action noise std: *[0-9.]+' $OUT/train_$N.log | tail -1), from $new"
fi
evals $N $OUT/$N.pt
$RUN rl/scripts/export_policy.py --ckpt $C/$OUT/$N.pt --task Rsp-Scratch-v2 --out $C/$OUT/policy_$N > $OUT/export_$N.log 2>&1
say "$N: $(grep -a '^exported' $OUT/export_$N.log || echo 'export failed')"
$RUN rl/scripts/check_runner_parity.py --policy_dir $C/$OUT/policy_$N --task Rsp-Scratch-v2 --joints command > $OUT/parity_$N.log 2>&1
say "$N: runner parity $(grep -a '^PASS\|^FAIL' $OUT/parity_$N.log || echo 'did not run')"
say "scratch v2 $N done"
touch $OUT/DONE
