#!/usr/bin/env bash
# Drive the simulated robot with the keyboard (WASD), 12/04. The walking policy is r1 (blind, 5.6 cm stairs).
#
#   tools/sim_drive.sh [site|room] [start]
#     site (default): the construction site set; start "home" (the gate, default) or "deck" (on the deck
#                     before the weld sign) or any sim_live --start value "dx,dy,yaw[,dz]"
#     room:           the room with the stairs
#   GUI=0 VIDEO=1 tools/sim_drive.sh   no window (no display): record data/videos/drive_<time>.mp4 instead
#   UI=web tools/sim_drive.sh          drive from the control page http://localhost:8080 (rsp_dashboard:
#                                      motor map with the simulator's joint torques, lidar, IMU, E-STOP)
#                                      instead of the keyboard in this terminal
#   CAM=1                              also the arm camera (site scene only; the page shows it, ~1 GB more GPU)
#
# Starts: the simulator (Isaac container, its window follows the robot), sim_bridge (ROS container,
# background), and key_teleop in this terminal:
#   w / s forward / backward   a / d turn   q / e step sideways   1 2 3 speed   space stop   Ctrl-C quit
# Quitting stops the bridge, which tells the simulator to end.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
SCENE="${1:-site}"; START="${2:-home}"
if docker ps --format '{{.Names}}' | grep -q rospider-isaac; then
  echo "another Isaac container is running (the GPU takes one at a time):"; docker ps --format '  {{.Names}} {{.RunningFor}}'; exit 1
fi
C=/home/dev/rospider
R1="$(cat data/outputs/nav/r1_blind_env.txt)"
case "$START" in
  home) ST="0,0,0" ;;
  deck) ST="8.8,5.5,70,0.336" ;;
  *)    ST="$START" ;;
esac
SCENE_ENV=""; [ "$SCENE" = site ] && SCENE_ENV="RSP_SCENE=site RSP_SITE_ROBOT=1"
UI="${UI:-keys}"; CAM="${CAM:-0}"
if [ "$CAM" = 1 ]; then
  [ "$SCENE" = site ] || { echo "CAM=1 needs the site scene (the arm camera is on the site robot)"; exit 1; }
  SCENE_ENV="$SCENE_ENV RSP_ARM_CAM=1"
fi
if [ "$UI" = web ] && ss -ltn 2>/dev/null | grep -q ':8080 '; then echo "port 8080 is taken (another dashboard?)"; exit 1; fi
STAMP=$(date +%m%d_%H%M)
LOG=data/outputs/nav/drive_${STAMP}_sim.log
VID=""; [ "${VIDEO:-0}" = 1 ] && VID="--video $C/data/videos/drive_${STAMP}.mp4"
mkdir -p data/outputs/nav
echo "starting the simulator ($SCENE, start $ST) ... log $LOG"
(env RSP_MODEL=rospider_walk RSP_WEIGHTS= $R1 $SCENE_ENV RSP_GUI="${GUI:-1}" ./rospider rl rl/scripts/sim_live.py \
   --ckpt $C/data/outputs/scratch_stairs/r1.pt --task Rsp-ScratchMixed-v1 --real --start "$ST" \
   --max_secs 3600 --idle_secs 900 --out $C/data/outputs/nav/drive_${STAMP}_sim.npz $VID > "$LOG" 2>&1 &)
for _ in $(seq 1 150); do grep -aq "^LIVE " "$LOG" 2>/dev/null && break; sleep 2; done
grep -aq "^LIVE " "$LOG" || { echo "the simulator did not start:"; grep -a "Traceback" -A8 "$LOG" | tail -12; exit 1; }

BRIDGE=rsp-drive-bridge
CAMERA=rsp-drive-camera
PAGE=rsp-drive-dashboard
cleanup() {
  # the simulator's stop flag straight to its command port (docker stop does not let the bridge send it)
  python3 -c 'import socket, struct; socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"RSPC" + struct.pack("<3fB", 0, 0, 0, 1), ("127.0.0.1", 47002))' || true
  docker stop -t 5 "$BRIDGE" >/dev/null 2>&1 || true
  docker stop -t 2 "$CAMERA" >/dev/null 2>&1 || true
  docker stop -t 2 "$PAGE" >/dev/null 2>&1 || true     # run with -T: Ctrl-C ends compose, not the container (12/04)
  echo "stopped: the simulator writes its files and ends"
}
trap cleanup EXIT
(cd docker && docker compose --profile isaac run --rm -T --name "$BRIDGE" ros bash -lc \
   "source $C/ws/install/setup.bash && ros2 run rsp_sim_io sim_bridge --ros-args -r __ns:=/rsp -p scan_every:=2" \
   > "$REPO/data/outputs/nav/drive_${STAMP}_bridge.log" 2>&1 &)
# (the log path is absolute: this subshell is in docker/; a relative one made the redirection fail and the
# bridge never started, first test 12/04)
for _ in $(seq 1 30); do grep -aq "simulator" "$REPO/data/outputs/nav/drive_${STAMP}_bridge.log" 2>/dev/null && break; sleep 1; done
if [ "$CAM" = 1 ]; then
  (cd docker && docker compose --profile isaac run --rm -T --name "$CAMERA" ros bash -lc \
     "source $C/ws/install/setup.bash && ros2 run rsp_sim_io sim_camera --ros-args -r __ns:=/rsp" \
     > "$REPO/data/outputs/nav/drive_${STAMP}_camera.log" 2>&1 &)
fi
if [ "$UI" = web ]; then
  echo "control page: http://localhost:8080  (W A S D, Q E, 1 2 3, Space stop, Esc E-STOP). Ctrl-C here quits"
  # the simulator has no cmd_gate: the page drives /cmd_vel itself, and its E-STOP holds that at zero
  (cd docker && docker compose --profile isaac run --rm -T --name "$PAGE" ros bash -lc \
     "source $C/ws/install/setup.bash && ros2 run rsp_dashboard dashboard --ros-args -r __ns:=/rsp -r scan:=scan_raw \
      -p cmd_topic:=/cmd_vel -p arm_states:=arm_joint_states -p image_topic:=/rsp/depth_cam/rgb/image_raw")
else
  echo "keyboard: this terminal. w/s forward/back, a/d turn, q/e sideways, 1 2 3 speed, space stop, Ctrl-C quit"
  (cd docker && docker compose --profile isaac run --rm ros bash -lc \
     "source $C/ws/install/setup.bash && ros2 run rsp_teleop key_teleop --ros-args -r __ns:=/rsp -r cmd_vel_teleop:=/cmd_vel")
fi
