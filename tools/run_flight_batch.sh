#!/usr/bin/env bash
# Round trips over the full flight of stairs in the simulated room (docs/design/nav-plan.md 5.5).
#   tools/run_flight_batch.sh <policy, e.g. f15> <first number> <count> [climb speed, default 0.15]
# Needs the maps flight_lower and flight_upper_keepout (commands in nav-plan.md 5.5). Real-sensor mode.
#   EXTRA="truth:=false start:=home"  as on the robot: no true pose is used (visit_places.py)
#   SIM_ENV="RSP_SCAN_BLACKOUT=1"  more simulator settings, here: the policy gets no front height map (blind)
#   UP_MAP, EXITS=0 (the pose after the stairs is the odometry's, not the exit place), RISER
cd "$(dirname "$0")/.."
P="$1"; N0="$2"; CNT="$3"; V="${4:-0.15}"
UP="${UP_MAP:-flight_upper_keepout.yaml}"; E1=":up_exit"; E2=":down_exit"; [ "$EXITS" = 0 ] && { E1=""; E2=""; }
F15="$(cat data/outputs/nav/f15_env.txt)"; M=/home/dev/rospider/data/outputs/nav/maps
for i in $(seq "$N0" $((N0 + CNT - 1))); do
  echo "== g${i}_$P $(date +%T)"
  REAL=1 ROS_ARGS="places:=places_flight.yaml map:=$M/flight_lower.yaml $EXTRA visit_list:=stairs_bottom,stairs:90:1.6:$V:$UP$E1,landing,landing_far,stairs_top,stairs:-90:1.6:0.10:flight_lower.yaml$E2,home" \
    timeout 1500 tools/run_room_nav.sh "g${i}_$P" "scratch_house/$P.pt" Rsp-ScratchHouse-v1 $F15 RSP_ROOM_STAIRS=1 RSP_ROOM_STEPS=6 RSP_ROOM_RISER="${RISER:-0.16}" $SIM_ENV
  grep -a "stairs end\|FELL\|initial pose\|heading error" "data/outputs/nav/g${i}_${P}_ros.log" | sed 's/^.*visit_places\]: //' | cut -c1-160
done
