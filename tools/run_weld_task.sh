#!/usr/bin/env bash
# The whole task in the simulator, as a chain of three runs (docs/design/final-plan.md 8.5):
#   A  walk: home -> stairs -> up the flight -> the weld station on the landing   (Nav2, per-level maps, no true pose used)
#   B  work: look for the seam from where the walk REALLY ended, be put right, follow the seam with the laser
#   C  walk: weld station -> down the flight -> home
#   tools/run_weld_task.sh <name> [policy, default f18] [extra sim_weld.py arguments ...]
#   RISER (default 0.14) sets the flight.
# The three runs are separate simulations: the walking model has the arm fixed (rospider_walk),
# the arm model has the body fixed in space (rospider.usd). What B gets from A is the true pose
# error at the station; what C gets from B is nothing (it starts at the station's own pose).
cd "$(dirname "$0")/.."
N="$1"; P="${2:-f18}"; shift; shift 2>/dev/null
R="${RISER:-0.14}"; TOP=$(python3 -c "print(round(6*$R,3))")
#   Another policy family: CKPT (path under data/outputs), TASK, ENVFILE, as in tools/climb_test.sh.
F15="$(cat "${ENVFILE:-data/outputs/nav/f15_env.txt}")"; M=/home/dev/rospider/data/outputs/nav/maps
CK="${CKPT:-scratch_house/$P.pt}"; TK="${TASK:-Rsp-ScratchHouse-v1}"
ROOM="RSP_ROOM_STAIRS=1 RSP_ROOM_STEPS=6 RSP_ROOM_RISER=$R"
#   SKIP_A=1 reuses the walk up of an earlier run with the same name.
[ -n "$SKIP_A" ] || {
echo "== A walk up $(date +%T)"
REAL=1 ROS_ARGS="places:=places_flight.yaml map:=$M/flight_lower.yaml truth:=false start:=home visit_list:=stairs_bottom,stairs:90:1.6:0.15:flight_upper_keepout.yaml:up_exit,weld_station" \
  timeout 1500 tools/run_room_nav.sh "${N}_up" "$CK" "$TK" $F15 $ROOM
}
grep -aq "VISIT_END 2/2 places" "data/outputs/nav/${N}_up_ros.log" || { echo "TASK_END $N: failed in A (walk up)"; exit 1; }
ERR=$(./rospider shell "cd /home/dev/rospider && python3 tools/arrival_error.py data/outputs/nav/${N}_up 4.4 4.5 -90" 2>/dev/null | grep -E '^-?[0-9.]+,-?[0-9.]+,-?[0-9.]+$')
echo "== B work $(date +%T): arrived $ERR (m, m, deg) off the station"
./rospider rl rl/scripts/sim_weld.py --name "${N}_weld" --laser --trials 1 --arrive="$ERR" --video "$@" > "data/outputs/nav/${N}_weld.log" 2>&1
grep -a "^WELD 1\|^WELD_END" "data/outputs/nav/${N}_weld.log" | cut -c1-900
grep -aq "^WELD_END 1/1" "data/outputs/nav/${N}_weld.log" || { echo "TASK_END $N: failed in B (seam work)"; exit 1; }
echo "== C walk down $(date +%T)"
REAL=1 SIM_ARGS="--start 3.6,3.7,-90,$TOP" ROS_ARGS="places:=places_flight.yaml map:=$M/flight_upper_keepout.yaml truth:=false start:=weld_station visit_list:=stairs_top,stairs:-90:1.6:0.10:flight_lower.yaml:down_exit,home" \
  timeout 1500 tools/run_room_nav.sh "${N}_down" "$CK" "$TK" $F15 $ROOM
grep -aq "VISIT_END 2/2 places" "data/outputs/nav/${N}_down_ros.log" || { echo "TASK_END $N: failed in C (walk down)"; exit 1; }
echo "TASK_END $N: walked up, followed the seam, walked down and home $(date +%T)"
