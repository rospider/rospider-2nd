#!/usr/bin/env bash
# v4 stage 3 (11/15): stage 1 lost the 56 mm set under the camera view (0.97 -> 0.85) while
# gaining everywhere else. Same conditions as stage 1, only the terrain mix moves back toward
# the set (set 0.50, wide 0.10, rough 0.15, slope 0.05, flat 0.20) and the riser range narrows
# to 30-70 mm. Starts from the stage 1 best. Then limits -> limits_v4_stairs, export -> policy_stairs.
#
#   rl/scripts/v4_stairs.sh [rounds, default 3] [iterations per round, default 1000]
cd "$(dirname "$0")/../.."
ROUNDS="${1:-3}"; IT="${2:-1000}"
OUT=data/outputs/v4
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
COMMON="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_WEIGHTS="
B1=$(cat $OUT/rounds/best_ckpt.txt)
say "v4 stairs rounds: $ROUNDS x $IT from $(basename "$B1")"
# shellcheck disable=SC2086
env $COMMON RSP_RISER=0.030,0.070 RSP_V4_MIX=0.50,0.10,0.15,0.05,0.20 RS_SET_LO=0.056 RS_SET_HI=0.056 \
    RSP_SCAN_DROP=0.2 RSP_SCAN_BLACKOUT=0.2 RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3 \
    RSP_ACT_DELAY=1 RSP_SERVO_RAMP=1 RSP_BODY_W=-15.0 RSP_MAX_FELL=0.9 RSP_SCORE_KEY=clean \
    RSP_EVAL_SECS=45 RSP_EVAL=rsp RSP_TASK=Rsp-Mixed-v4 RSP_EXP=rsp_mixed_v4 \
    RSP_TRAIN_ARGS="agent.algorithm.learning_rate=1e-5 agent.algorithm.gamma=0.973 agent.algorithm.lam=0.868" \
    RSP_EVAL_ARGS="--task Rsp-Mixed-v4-Play --heading_hold" RSP_OUT=$OUT/rounds_stairs RSP_START_CKPT="$B1" \
    rl/scripts/stairs_rounds.sh "$ROUNDS" "$IT" >> $OUT/rounds_stairs.out 2>&1
say "stairs rounds done: $(tail -1 $OUT/rounds_stairs/log.txt)"
B3=$(cat $OUT/rounds_stairs/best_ckpt.txt 2>/dev/null)
if [ -f "$B3" ]; then
  rl/scripts/limits.sh "$B3" $OUT/limits_v4_stairs RSP_SERVO_RAMP=1
  d=$OUT/policy_stairs; mkdir -p $d
  # shellcheck disable=SC2086
  env $COMMON ./rospider rl rl/scripts/export_policy.py --ckpt "/home/dev/rospider/${B3#$PWD/}" --task Rsp-Mixed-v4 \
      --out "/home/dev/rospider/$d" > $d/export.log 2>&1
  # shellcheck disable=SC2086
  env $COMMON ./rospider rl rl/scripts/check_runner_parity.py --policy_dir "/home/dev/rospider/$d" \
      --task Rsp-Mixed-v4-Play > $d/parity.log 2>&1
  say "export policy_stairs: parity $(grep -aE 'PASS|FAIL' $d/parity.log | tail -1)"
fi
say "stairs stage: done"
touch $OUT/DONE_STAIRS
