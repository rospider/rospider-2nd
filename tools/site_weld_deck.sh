#!/usr/bin/env bash
# Copied from the session scratchpad (12/04). site-plan.md S6/S7.
# S6 on the deck: start at zone_look, marker approach, weld pass, with video
cd "$(dirname "$0")/.."
if docker ps --format "{{.Names}}" | grep -q rospider-isaac; then echo "another Isaac container is running; not starting"; docker ps --format "{{.Names}} {{.RunningFor}}"; exit 1; fi
M=/home/dev/rospider/data/outputs/nav/maps
R1="$(cat data/outputs/nav/r1_blind_env.txt)"
N="${1:-s6_deck1}"; ST="${2:-8.8,5.5,70,0.336}"
REAL=1 SIM_ARGS="--start $ST" ROS_ARGS="places:=places_site.yaml start:=zone_look truth:=false arm_cam:=true weld:=true detector:=${DET:-depth} map:=$M/site_deck_keepout.yaml visit_list:=zone:weld_station,weld:weld_station" \
  timeout 1500 tools/run_room_nav.sh "$N" scratch_stairs/r1.pt Rsp-ScratchMixed-v1 $R1 RSP_SCENE=site RSP_SITE_ROBOT=1 RSP_ARM_CAM=1 RSP_TOOL=0.014,0,0.1271 RSP_ARM_KP=${KP:-100} RSP_ARM_KD=${KD:-2} RSP_CAM_DUMP=/home/dev/rospider/data/outputs/site/cam_$N
grep -a "zone\|weld\|arm:\|seam\]" data/outputs/nav/${N}_ros.log | grep -v "frames:" | sed 's/^.*\]: //' | tail -25
grep -a "WELD_FX\|Traceback\|Error" data/outputs/nav/${N}_sim.log | grep -v Warning | head
echo S6_DONE
