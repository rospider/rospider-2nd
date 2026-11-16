#!/usr/bin/env bash
# v4 (docs/design/final-plan.md section 6): one policy for flat, rough, slopes and the stair set.
#   1. limits of the starting policy (18 Hz stair policy), as trained and with the servo ramp
#   2. Rsp-Mixed-v4 rounds, warm start from it
#   3. limits of the best v4 checkpoint
# Training conditions: 18 Hz, action delay 0-1 tick, servo move-time ramp, front map as the arm
# camera sees it (47 deg down, 71 x 48 deg, 0.3-3 m) with 20 % of cells blanked and the whole
# map blank in 20 % of episodes, body contact penalty -15, resume lr 1e-5.
# The round score is the 56 mm set under these training conditions (so it includes blind runs).
#
#   rl/scripts/v4_run.sh [rounds, default 6] [iterations per round, default 1000]
cd "$(dirname "$0")/../.."
ROUNDS="${1:-6}"; IT="${2:-1000}"
OUT=data/outputs/v4
mkdir -p "$OUT"
LOG=$OUT/log.txt
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
START=data/logs/rsl_rl/rsp_stairs_v3v2_18hz/2026-11-10_16-09-19/model_14585.pt

[ -f $OUT/limits_base/DONE ] || { say "limits: start policy as trained"; rl/scripts/limits.sh $START $OUT/limits_base; }
[ -f $OUT/limits_base_ramp/DONE ] || { say "limits: start policy with the servo ramp"; rl/scripts/limits.sh $START $OUT/limits_base_ramp RSP_SERVO_RAMP=1; }

say "v4 rounds: $ROUNDS x $IT"
env RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_RISER=0.010,0.060 RS_SET_LO=0.056 RS_SET_HI=0.056 RSP_CLEAR_H=0.08 \
    RSP_SCAN_X0=0.42 RSP_SCAN_DROP=0.2 RSP_SCAN_BLACKOUT=0.2 RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3 \
    RSP_ACT_DELAY=1 RSP_SERVO_RAMP=1 RSP_BODY_W=-15.0 RSP_MAX_FELL=0.9 RSP_WEIGHTS= RSP_SCORE_KEY=clean \
    RSP_EVAL_SECS=45 RSP_EVAL=rsp RSP_TASK=Rsp-Mixed-v4 RSP_EXP=rsp_mixed_v4 \
    RSP_TRAIN_ARGS="agent.algorithm.learning_rate=1e-5 agent.algorithm.gamma=0.973 agent.algorithm.lam=0.868" \
    RSP_EVAL_ARGS="--task Rsp-Mixed-v4-Play --heading_hold" RSP_OUT=$OUT/rounds RSP_START_CKPT=$PWD/$START \
    rl/scripts/stairs_rounds.sh "$ROUNDS" "$IT" >> $OUT/rounds.out 2>&1
say "rounds done: $(tail -1 $OUT/rounds/log.txt)"

B=$(cat $OUT/rounds/best_ckpt.txt 2>/dev/null)
if [ -f "$B" ]; then
  say "limits: v4 best $(basename "$B")"
  rl/scripts/limits.sh "$B" $OUT/limits_v4 RSP_SERVO_RAMP=1
fi
say "done"
touch $OUT/DONE
