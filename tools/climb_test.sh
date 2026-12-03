#!/usr/bin/env bash
# Counts climbs of the room's stairs, simulator only (sim_live.py --climb_test; nav-plan.md 5.5).
#   tools/climb_test.sh <name> <policy, e.g. f15> <climbs> [sim_live arguments ...]
#   STEPS=6 RISER=0.16 (defaults) set the flight; START (default 3.0,0.5,90: 0.62 m before the
#   first riser) the start pose; SEED0 (default 101) the first seed.
#   SIM_ENV="RSP_SCAN_BLACKOUT=1": more simulator settings, here no front height map (blind).
#   Another policy family: CKPT (path under data/outputs), TASK, ENVFILE (its simulator settings), e.g. the blind
#   from-scratch policy r1: CKPT=scratch_stairs/r1.pt TASK=Rsp-ScratchMixed-v1 ENVFILE=data/outputs/nav/r1_blind_env.txt RISER=0.056
# ONE CLIMB PER SIMULATOR PROCESS, seeds SEED0, SEED0+1, ...: repeating climbs inside one process
# (env.reset between them) gave about half the success of a first climb on 11/24, cause not found.
# Output: data/outputs/nav/climb/<name>.log (the CLIMB lines), simulator logs in <name>_<seed>.sim.log.
cd "$(dirname "$0")/.."
N="$1"; P="$2"; T="$3"; shift 3
C=/home/dev/rospider; O=data/outputs/nav/climb; mkdir -p $O; : > $O/$N.log
S0="${SEED0:-101}"; UP=0
for SEED in $(seq "$S0" $((S0 + T - 1))); do
  env RSP_MODEL=rospider_walk RSP_WEIGHTS= $(cat "${ENVFILE:-data/outputs/nav/f15_env.txt}") RSP_ROOM_STAIRS=1 RSP_ROOM_STEPS="${STEPS:-6}" RSP_ROOM_RISER="${RISER:-0.16}" $SIM_ENV \
    ./rospider rl rl/scripts/sim_live.py --ckpt $C/data/outputs/${CKPT:-scratch_house/$P.pt} --task "${TASK:-Rsp-ScratchHouse-v1}" \
    --start "${START:-3.0,0.5,90}" --climb_test 1 --seed "$SEED" "$@" > $O/${N}_$SEED.sim.log 2>&1
  L="$(grep -a "^CLIMB 1" $O/${N}_$SEED.sim.log || echo "CLIMB 1: no result (see $O/${N}_$SEED.sim.log)")"
  echo "seed $SEED ${L#CLIMB 1: }" | tee -a $O/$N.log
  case "$L" in *": up after"*) UP=$((UP + 1));; esac
done
echo "CLIMB_TOTAL $UP/$T up; $P steps ${STEPS:-6} x ${RISER:-0.16} m, seeds $S0.., arguments: $*" | tee -a $O/$N.log
