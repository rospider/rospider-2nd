#!/usr/bin/env bash
# Copied from the session scratchpad (12/04). site-plan.md S6/S7.
# S7: the whole mission in one run, no truth: start -> stairs up -> marker -> weld -> stairs down -> start, with video
cd "$(dirname "$0")/.."
if docker ps --format "{{.Names}}" | grep -q rospider-isaac; then echo "another Isaac container is running; not starting"; docker ps --format "{{.Names}} {{.RunningFor}}"; exit 1; fi
M=/home/dev/rospider/data/outputs/nav/maps
R1="$(cat data/outputs/nav/r1_blind_env.txt)"
N="${1:-s7_full1}"; shift
REAL=1 ROS_ARGS="places:=places_site.yaml start:=home truth:=false arm_cam:=true weld:=true detector:=${DET:-both} map:=$M/site_lower.yaml visit_list:=gate,yard,past_wall,stairs_bottom,stairs:90:2.4:0.15:site_deck_keepout.yaml:up_exit,zone_look,zone:weld_station,weld:weld_station,stairs_top,stairs:-90:2.4:0.10:site_lower.yaml:down_exit,past_wall,yard,home" \
  timeout 3000 tools/run_room_nav.sh "$N" scratch_stairs/r1.pt Rsp-ScratchMixed-v1 $R1 RSP_SCENE=site RSP_SITE_ROBOT=1 RSP_ARM_CAM=1 RSP_TOOL=0.014,0,0.1271 RSP_ARM_KP=${KP:-100} RSP_ARM_KD=${KD:-2} "$@"
grep -a "PLACE\|VISIT_END\|zone:\|weld:" data/outputs/nav/${N}_ros.log | sed 's/^.*\]: //' | tail -30
grep -a "WELD_FX\|IMU yaw model\|LIVE_END" data/outputs/nav/${N}_sim.log | head
echo S7_DONE
