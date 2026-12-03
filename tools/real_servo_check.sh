#!/usr/bin/env bash
# A walking policy under the servo as measured on the robot (scratch-plan 8, "v2" conditions),
# blind (no front map), before it goes on the board (docs/design/board-plan.md 3).
#
#   tools/real_servo_check.sh <checkpoint (host path)> <output folder> [extra env assignments...]
#
# Runs, each with v1 (training) conditions and with v2 (robot) conditions:
#   stairs  : eval_terrain --kind set, 16-66 mm, blind, 0.15 m/s forward
#   flat    : eval_flat --more (back, side, turn, arcs), blind
# v2 = servo speed 3.0-3.6 rad/s, target 0-2 ticks late, commanded joints in the observation.
# CHECK_PER robots per value [512], CHECK_SEED [7]. Output: <folder>/{v1,v2}_{stairs,flat}.{log,txt}.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CK="$1"; OUT="$2"; shift 2
case "$CK" in /*) ;; *) CK="$ROOT/$CK" ;; esac
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
[ -f "$CK" ] || { echo "checkpoint not found: $CK" >&2; exit 1; }
mkdir -p "$OUT"
CC="/home/dev/rospider/${CK#$ROOT/}"
PER="${CHECK_PER:-512}"; SEED="${CHECK_SEED:-7}"
BASE="RSP_MODEL=rospider_walk RSP_WEIGHTS= RSP_DECIMATION=11 RSP_SERVO_RAMP=1 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_SCAN_DROP=0.1 RSP_SCAN_BLACKOUT=1"
declare -A COND=(
  [v1]=""
  [v2]="RSP_ACT_DELAY=2 RSP_SERVO_VEL=3.0,3.6 RSP_OBS_CMD=1"
)
say() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
for c in v1 v2; do
  # shellcheck disable=SC2086
  env $BASE ${COND[$c]} "$@" "$ROOT/rospider" rl rl/scripts/eval_terrain.py --ckpt "$CC" --kind set \
    --task Rsp-ScratchMixed-v1-Play --lo 0.016 --hi 0.066 --rows 6 --per_level "$PER" --seed "$SEED" > "$OUT/${c}_stairs.log" 2>&1
  grep -a '^RESULT' "$OUT/${c}_stairs.log" > "$OUT/${c}_stairs.txt"
  say "$c stairs: $(wc -l < "$OUT/${c}_stairs.txt") rows"
  # shellcheck disable=SC2086
  env $BASE ${COND[$c]} "$@" "$ROOT/rospider" rl rl/scripts/eval_flat.py --ckpt "$CC" --task Rsp-ScratchFlatV-v1 \
    --per 128 --seed "$SEED" --more > "$OUT/${c}_flat.log" 2>&1
  grep -a -A 18 '^command ' "$OUT/${c}_flat.log" > "$OUT/${c}_flat.txt"
  say "$c flat: $(wc -l < "$OUT/${c}_flat.txt") lines"
done
say done
touch "$OUT/DONE"
