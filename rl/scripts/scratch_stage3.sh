#!/usr/bin/env bash
# From-scratch walking, stage 3 (docs/design/scratch-plan.md 5): continue a stage 2 policy with the
# action noise restored to 0.10 (stage 2 ended at 0.02-0.03 and its slope had flattened) and a
# stronger stand pose penalty. All directions, as stage 2.
#
#   rl/scripts/scratch_stage3.sh <arm: clock | pure> [iterations, default 1000]
cd "$(dirname "$0")/../.."
ARM="$1"; IT="${2:-1000}"
OUT=data/outputs/scratch
C=/home/dev/rospider
LOGS=data/logs/rsl_rl/rsp_scratch_v1
name=${ARM}_3
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
[ -f $OUT/$name.done ] && exit 0
[ -f $OUT/${ARM}_2.pt ] || { say "$name: no $OUT/${ARM}_2.pt"; exit 1; }
[ "$ARM" = clock ] && K="RSP_CLOCK=1" || K="RSP_CLOCK=0"
COMMON="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_WEIGHTS= RSP_SERVO_RAMP=1"
ENVS="$K RSP_SCR_VX=-0.10,0.22 RSP_SCR_VY=-0.08,0.08 RSP_SCR_WZ=-0.6,0.6 RSP_STAND_W=-2"
ws=$LOGS/ws_$name; mkdir -p $ws
env RSP_MODEL=rospider_walk RSP_WEIGHTS= ./rospider rl rl/scripts/set_noise.py $C/$OUT/${ARM}_2.pt $C/$ws/model_0.pt 0.1 >> $OUT/log.txt 2>&1
[ -f $ws/model_0.pt ] || { say "$name: set_noise failed"; exit 1; }
say "$name: train $IT iterations from ${ARM}_2.pt, noise 0.10, stand pose -2"
# shellcheck disable=SC2086
env $COMMON RSP_ACT_DELAY=1 $ENVS ./rospider rl rl/scripts/train.py --task Rsp-Scratch-v1 --headless \
  --num_envs 2048 --max_iterations "$IT" --seed 1 --resume --load_run "$(basename $ws)" --checkpoint model_0.pt \
  > $OUT/train_$name.log 2>&1
run=$(ls -1dt $LOGS/*/ | grep -v '/ws_' | head -1)
new=$(ls -1 "$run"model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
[ -f "$new" ] || { say "$name: training failed, see train_$name.log"; exit 1; }
cp "$new" $OUT/$name.pt
say "$name: $(grep -aoE 'Mean action noise std: *[0-9.]+' $OUT/train_$name.log | tail -1), from $new"
for mode in "" "--more"; do
  # shellcheck disable=SC2086
  env $COMMON $ENVS ./rospider rl rl/scripts/eval_flat.py --ckpt $C/$OUT/$name.pt --task Rsp-Scratch-v1 \
    --per 128 $mode > $OUT/flat${mode#-}_$name.log 2>&1
  grep -a -A 18 '^command ' $OUT/flat${mode#-}_$name.log > $OUT/flat${mode#-}_$name.txt
done
touch $OUT/$name.done
