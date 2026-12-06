#!/usr/bin/env bash
# Walking policies under the robot's servo and disturbances, blind (12/05, user: train with that noise;
# docs/design/board-plan.md 3, scratch-plan.md 6.7). Compares checkpoints in the same conditions:
#
#   tools/robust_check.sh <output folder> <checkpoint (host path)>...
#   CONDS="v2 harsh" SEEDS="7" tools/robust_check.sh ...     a subset
#
# Each condition: the 16-66 mm stair set at 0.15 m/s forward, CHECK_PER [512] robots per height, for each seed in
# SEEDS [7 17 27]; and the 17 flat commands, 128 robots each, seed 7. All blind and with the commanded joints
# observed (RSP_OBS_CMD=1), as on the robot (board-plan.md 3).
#   v2       the servo as measured on 2026-11-17: 3.0-3.6 rad/s, target 0-2 policy ticks (0-110 ms) late
#   harsh    v2 and worse, the kind of noise r1n was trained on (so in r1n's training range): servo 2.4-3.0 rad/s,
#            whole pulses, deadband 0-3 pulses, PD stiffness 0.4-1.0, pushes +-0.3 m/s every 6-12 s, base
#            0.2-0.5 kg heavier, observation noise (RSP_EVAL_ROBUST=1 keeps pushes/gains/noise in the eval scripts)
#   held     held out, nothing like it in any training (rl/scripts/eval_faults.py): v2 servo, bus at 16.2 Hz
#            (some targets dropped), joint zero offsets +-2 deg, holding deadband 2-3 pulses per joint, floor
#            friction 0.3-0.6
#   lowbat   held out: servo 1.8-2.4 rad/s and torque limit 2.0 N m (2.45 nominal), base 0.2-0.5 kg heavier
#   dead     held out: v2, and tibla_LF (ID 1, unresponsive on 11/17) holds its stance angle
# Ablations (not in the default CONDS): hz off latch fric (the parts of held), slow eff heavy (lowbat),
# dfem dcox limp (dead: femur / coxa frozen, tibia limp). NOFLAT=1 skips the flat commands.
# "fell" in the results = the body (base_link) touched the ground (> 1 N), not necessarily a fall over.
# Output: <folder>/<ckpt>_<cond>_stairs_s<seed>.{log,txt}, <ckpt>_<cond>_flat.{log,txt}; then
# tools/robust_summary.py <folder> writes <folder>/summary.md
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$1"; shift
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
mkdir -p "$OUT"
PER="${CHECK_PER:-512}"; SEEDS="${SEEDS:-7 17 27}"; CONDS="${CONDS:-v2 harsh held lowbat dead}"
BASE="RSP_MODEL=rospider_walk RSP_WEIGHTS= RSP_DECIMATION=11 RSP_SERVO_RAMP=1 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_SCAN_DROP=0.1 RSP_SCAN_BLACKOUT=1 RSP_OBS_CMD=1 RSP_ACT_DELAY=2"
declare -A COND=(
  [v2]="RSP_SERVO_VEL=3.0,3.6"
  [harsh]="RSP_SERVO_VEL=2.4,3.0 RSP_SERVO_PULSE=0.004189 RSP_SERVO_DEADBAND=0.0126 RSP_EVAL_ROBUST=1 RSP_GAINS=0.4,1.0,0.5,2.0 RSP_PUSH=0.3,6,12 RSP_MASS=0.2,0.5"
  [held]="RSP_SERVO_VEL=3.0,3.6 RSP_CTRL_HZ=16.2 RSP_EVAL_OFFSET=2 RSP_EVAL_DB_LATCH=0.0084,0.0126 RSP_EVAL_FRICTION=0.3,0.6"
  [lowbat]="RSP_SERVO_VEL=1.8,2.4 RSP_EVAL_EFFORT=2.0 RSP_MASS=0.2,0.5"
  [dead]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_DEAD=tibla_LF_joint:freeze"
  # one part at a time (12/05 ablation, after the review: which part of held / lowbat / dead makes the difference)
  [hz]="RSP_SERVO_VEL=3.0,3.6 RSP_CTRL_HZ=16.2"
  [off]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_OFFSET=2"
  [latch]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_DB_LATCH=0.0084,0.0126"
  [fric]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_FRICTION=0.3,0.6"
  [slow]="RSP_SERVO_VEL=1.8,2.4"
  [eff]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_EFFORT=2.0"
  [heavy]="RSP_SERVO_VEL=3.0,3.6 RSP_MASS=0.2,0.5"
  [dfem]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_DEAD=femur_LF_joint:freeze"
  [dcox]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_DEAD=coxa_LF_joint:freeze"
  [limp]="RSP_SERVO_VEL=3.0,3.6 RSP_EVAL_DEAD=tibla_LF_joint:limp"
)
say() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
wait_gpu() { while docker ps --format '{{.Names}}' | grep -q rospider-isaac; do sleep 20; done; }   # one Isaac at a time
for CK in "$@"; do
  case "$CK" in /*) ;; *) CK="$ROOT/$CK" ;; esac
  [ -f "$CK" ] || { say "checkpoint not found: $CK"; continue; }
  CC="/home/dev/rospider/${CK#$ROOT/}"
  N=$(basename "$CK" .pt)
  for c in $CONDS; do
    for s in $SEEDS; do
      f="$OUT/${N}_${c}_stairs_s$s"
      [ -s "$f.txt" ] && continue                      # done before: a rerun only fills the gaps
      wait_gpu
      # shellcheck disable=SC2086
      env $BASE ${COND[$c]} "$ROOT/rospider" rl rl/scripts/eval_terrain.py --ckpt "$CC" --kind set \
        --task Rsp-ScratchMixed-v1-Play --lo 0.016 --hi 0.066 --rows 6 --per_level "$PER" --seed "$s" > "$f.log" 2>&1
      grep -a '^RESULT' "$f.log" > "$f.txt"
      say "$N $c stairs seed $s: $(wc -l < "$f.txt") rows; $(grep -a '^FAULTS' "$f.log" | head -1)"
    done
    f="$OUT/${N}_${c}_flat"
    [ -s "$f.txt" ] || [ "${NOFLAT:-0}" = 1 ] && continue
    wait_gpu
    # shellcheck disable=SC2086
    env $BASE ${COND[$c]} "$ROOT/rospider" rl rl/scripts/eval_flat.py --ckpt "$CC" --task Rsp-ScratchFlatV-v1 \
      --per 128 --seed 7 --more > "$f.log" 2>&1
    grep -a -A 18 '^command ' "$f.log" > "$f.txt"
    say "$N $c flat: $(wc -l < "$f.txt") lines; $(grep -a '^FAULTS' "$f.log" | head -1)"
  done
done
python3 "$ROOT/tools/robust_summary.py" "$OUT" | tee -a "$OUT/log.txt"
say done
touch "$OUT/DONE"
