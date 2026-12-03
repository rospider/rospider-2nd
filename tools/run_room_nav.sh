#!/usr/bin/env bash
# Autonomous driving in the simulated room, live: starts the simulator (Isaac container), waits
# until it sends, then runs the ROS stack with Nav2 through the places (docs/design/nav-plan.md).
#   tools/run_room_nav.sh <name> <checkpoint under data/outputs> [task, default Rsp-Scratch-v2] [env assignments for the simulator...]
#   e.g. tools/run_room_nav.sh n2_c3 scratch_v2/c3.pt
# Output: data/outputs/nav/<name>_places.csv, _trace.csv, _sim.npz, _sim.log, _ros.log, data/videos/nav_<name>.mp4
cd "$(dirname "$0")/.."
N="$1"; CKPT="$2"; TASK="${3:-Rsp-Scratch-v2}"; shift 3 2>/dev/null || shift $#
# VIDEO="" turns the video off.
# REAL=1: sensors as measured on the robot (sim_live.py --real). SIM_ARGS, ROS_ARGS: more arguments.
REAL_SIM=""; REAL_ROS="real:=false"; [ -n "$REAL" ] && { REAL_SIM="--real"; REAL_ROS="real:=true"; }
C=/home/dev/rospider; O=data/outputs/nav
mkdir -p $O
rm -f $O/${N}_sim.log
(env RSP_MODEL=rospider_walk RSP_WEIGHTS= "$@" ./rospider rl rl/scripts/sim_live.py --ckpt $C/data/outputs/$CKPT --task "$TASK" \
   --out $C/$O/${N}_sim.npz ${VIDEO---video $C/data/videos/nav_$N.mp4} --max_secs 1200 $REAL_SIM $SIM_ARGS > $O/${N}_sim.log 2>&1 &)
for _ in $(seq 1 120); do grep -aq "^LIVE " $O/${N}_sim.log 2>/dev/null && break; sleep 2; done
grep -aq "^LIVE " $O/${N}_sim.log || { echo "simulator did not start"; grep -a "Traceback" -A8 $O/${N}_sim.log | tail -12; exit 1; }
timeout 1300 ./rospider shell "cd $C && source ws/install/setup.bash && ros2 launch rsp_nav room_nav.launch.py out:=$C/$O/$N $REAL_ROS $ROS_ARGS" > $O/${N}_ros.log 2>&1
for _ in $(seq 1 30); do grep -aq "^LIVE_END" $O/${N}_sim.log && break; sleep 2; done
grep -a "PLACE\|VISIT_END\|start (room)" $O/${N}_ros.log | sed 's/^.*visit_places\]: //' | cut -c1-200
grep -a "^LIVE_END" $O/${N}_sim.log
