#!/usr/bin/env bash
# Runs after rl/scripts/v4_run.sh (waits for data/outputs/v4/DONE):
#   1. limits of the start policy again, with the corrected eval_terrain.py (11/14: stop measuring
#      after the pass distance), as trained and with the servo ramp -> limits_base2, limits_base_ramp2
#   2. "hard" rounds from the best v4 checkpoint: the ranges where the start policy and v4 stage 1
#      stop - riser to 80 mm, boxes to +-50 mm, slopes to 0.32 (18 deg), more slope columns
#   3. limits of the best hard checkpoint -> limits_v4_hard
#   4. export of both policies (ONNX + JSON) and the runner parity check
# The round score stays the 56 mm set under training conditions, so both stages compare directly.
#
#   rl/scripts/v4_after.sh [rounds, default 4] [iterations per round, default 1000]
cd "$(dirname "$0")/../.."
ROUNDS="${1:-4}"; IT="${2:-1000}"
OUT=data/outputs/v4
LOG=$OUT/log.txt
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
START=data/logs/rsl_rl/rsp_stairs_v3v2_18hz/2026-11-10_16-09-19/model_14585.pt
COMMON="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_WEIGHTS="

until [ -f $OUT/DONE ]; do pgrep -f "v4_run.sh" > /dev/null || { say "after: v4_run.sh ended without DONE, stopping"; exit 1; }; sleep 60; done

[ -f $OUT/limits_base2/DONE ] || { say "limits again: start policy as trained"; rl/scripts/limits.sh $START $OUT/limits_base2; }
[ -f $OUT/limits_base_ramp2/DONE ] || { say "limits again: start policy with the servo ramp"; rl/scripts/limits.sh $START $OUT/limits_base_ramp2 RSP_SERVO_RAMP=1; }

B1=$(cat $OUT/rounds/best_ckpt.txt 2>/dev/null)
[ -f "$B1" ] || { say "after: no v4 best checkpoint, stopping"; exit 1; }

say "v4 hard rounds: $ROUNDS x $IT from $(basename "$B1")"
# shellcheck disable=SC2086
env $COMMON RSP_RISER=0.010,0.080 RSP_ROUGH_H=0.05 RSP_SLOPE=0.32 RSP_V4_MIX=0.30,0.10,0.25,0.15,0.20 \
    RS_SET_LO=0.056 RS_SET_HI=0.056 \
    RSP_SCAN_DROP=0.2 RSP_SCAN_BLACKOUT=0.2 RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3 \
    RSP_ACT_DELAY=1 RSP_SERVO_RAMP=1 RSP_BODY_W=-15.0 RSP_MAX_FELL=0.9 RSP_SCORE_KEY=clean \
    RSP_EVAL_SECS=45 RSP_EVAL=rsp RSP_TASK=Rsp-Mixed-v4 RSP_EXP=rsp_mixed_v4 \
    RSP_TRAIN_ARGS="agent.algorithm.learning_rate=1e-5 agent.algorithm.gamma=0.973 agent.algorithm.lam=0.868" \
    RSP_EVAL_ARGS="--task Rsp-Mixed-v4-Play --heading_hold" RSP_OUT=$OUT/rounds_hard RSP_START_CKPT="$B1" \
    rl/scripts/stairs_rounds.sh "$ROUNDS" "$IT" >> $OUT/rounds_hard.out 2>&1
say "hard rounds done: $(tail -1 $OUT/rounds_hard/log.txt)"

B2=$(cat $OUT/rounds_hard/best_ckpt.txt 2>/dev/null)
if [ -f "$B2" ]; then
  say "limits: v4 hard best $(basename "$B2")"
  rl/scripts/limits.sh "$B2" $OUT/limits_v4_hard RSP_SERVO_RAMP=1
fi

export_one() {  # checkpoint (host path), folder name
  local c="/home/dev/rospider/${1#$PWD/}" d="$OUT/$2"
  mkdir -p "$d"
  # shellcheck disable=SC2086
  env $COMMON ./rospider rl rl/scripts/export_policy.py --ckpt "$c" --task Rsp-Mixed-v4 \
      --out "/home/dev/rospider/$d" > "$d/export.log" 2>&1
  # shellcheck disable=SC2086
  env $COMMON ./rospider rl rl/scripts/check_runner_parity.py --policy_dir "/home/dev/rospider/$d" \
      --task Rsp-Mixed-v4-Play > "$d/parity.log" 2>&1
  say "export $2: $(ls "$d" | tr '\n' ' ') parity: $(grep -aE 'PASS|FAIL' "$d/parity.log" | tail -1)"
}
export_one "$B1" policy
[ -f "$B2" ] && export_one "$B2" policy_hard
say "after: done"
touch $OUT/DONE_AFTER
