#!/usr/bin/env bash
# v5 step C main runs (docs/design/v5-plan.md C): the setting the pilots chose ("avgflat": start
# noise 0.10, adaptive schedule with desired_kl 0.005, reward on the averaged velocity, 30 % flat
# columns), from v4 stage 3, once per training seed, each followed by the full limits table.
#
#   rl/scripts/v5_run.sh [iterations, default 1200] [seeds, default "1 2 3"]
#
# Output: data/outputs/v5/main/s<seed>.pt, limits_s<seed>/ (limits.tsv, summary.tsv, flat commands), log.txt
cd "$(dirname "$0")/../.."
IT="${1:-1200}"
SEEDS="${2:-1 2 3}"
OUT="${V5_OUT:-data/outputs/v5/main}"   # V5_OUT: another folder for a repeat with changed defaults
C=/home/dev/rospider
LOGS=data/logs/rsl_rl/rsp_mixed_v5
N010=data/outputs/v5/start/model_21578_n010.pt
mkdir -p $OUT
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
COMMON="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_WEIGHTS= RSP_SERVO_RAMP=1"
TRAIN="RSP_RISER=0.030,0.070 RSP_V4_MIX=0.40,0.10,0.15,0.05,0.30 RS_SET_LO=0.056 RS_SET_HI=0.056 RSP_SCAN_DROP=0.2 RSP_SCAN_BLACKOUT=0.2 RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3 RSP_ACT_DELAY=1 RSP_BODY_W=-15.0"
for seed in $SEEDS; do
  [ -f $OUT/s$seed.done ] && continue
  if [ ! -f $OUT/s$seed.pt ]; then
    ws=$LOGS/ws_$(basename $OUT)_s$seed; mkdir -p $ws; cp $N010 $ws/model_0.pt
    say "seed $seed: train $IT iterations"
    # shellcheck disable=SC2086
    env $COMMON $TRAIN ./rospider rl rl/scripts/train.py --task Rsp-Mixed-v5 --headless --num_envs 2048 \
      --max_iterations "$IT" --seed "$seed" --resume --load_run "$(basename $ws)" --checkpoint model_0.pt \
      agent.algorithm.gamma=0.973 agent.algorithm.lam=0.868 agent.algorithm.learning_rate=1e-5 \
      agent.algorithm.desired_kl=0.005 > $OUT/train_s$seed.log 2>&1
    new=$(ls -1dt $LOGS/*/ | grep -v '/ws_' | head -1)
    new=$(ls -1 "$new"model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
    [ -f "$new" ] || { say "seed $seed: training failed, see train_s$seed.log"; continue; }
    cp "$new" $OUT/s$seed.pt
    say "seed $seed: $(grep -aoE 'Mean action noise std: *[0-9.]+' $OUT/train_s$seed.log | tail -1), from $new"
  fi
  rl/scripts/limits.sh $OUT/s$seed.pt $OUT/limits_s$seed RSP_SERVO_RAMP=1 RSP_PRIOR_VY=1 > $OUT/limits_s$seed.out 2>&1
  say "seed $seed: limits done: $(grep -a "^stairs_camera" $OUT/limits_s$seed/summary.tsv | grep 0.0560 | cut -f1-5 | tr '\n' ' ')"
  touch $OUT/s$seed.done
done
say "main done"
touch $OUT/DONE
