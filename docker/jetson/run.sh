#!/usr/bin/env bash
# Start / stop our stack in its container on the Jetson, from the PC.
#
#   docker/jetson/run.sh view  [ssh target]   our board driver READ-ONLY + sensors + policy + control page
#   docker/jetson/run.sh drive [ssh target]   the same, but the servos are driven: the page's buttons MOVE
#                                             THE ROBOT (stand, walk, torque off). Only on the user's go-ahead.
#   docker/jetson/run.sh sensors [ssh target]   the vendor's depth camera (Aurora 930) and lidar (LD19) drivers
#                                               on the Jetson's host, run as they are (their files are not touched)
#   docker/jetson/run.sh stop  [ssh target]     our container and those sensor drivers
#   docker/jetson/run.sh logs  [ssh target]
#
# sensors (12/06): the camera and lidar drivers are not in our image; the vendor's are installed on the host
# (~/ros2_ws peripherals, ~/third_party/aurora_ws) and publish /depth_cam/... and /scan_raw on the same
# ROS_DOMAIN_ID 10 as our container (host network), so our nodes and the page see them like any topic. A
# USB camera can be opened by one driver only, but any number of nodes can subscribe to its topics.
# Logs and pids: ~/rsp_ws/run/sensor_<name>.{log,pid}.
#
# view: nothing is written to the servos (rsp_hw readonly, servo bridge not armed), so the robot cannot move;
# the page's buttons and keys run the whole chain (stand ramp, walking policy) as a dry run.
# Policy: ~/rsp_ws/policy/$POLICY on the Jetson (default policy_r1n), mounted read-only.
# 새 보행 button (12/13): ~/rsp_ws/policy/$GAIT_POLICY (default policy_v5p, the tripod prior alone) if it is there.
# Needs /dev/rrc free: the vendor autostart (start_app_node.service) must not be running; this script refuses if it is.
# The control page is then at http://<jetson>:8080 (Tailscale: http://100.109.14.82:8080).
set -uo pipefail
CMD="${1:-view}"
J="${2:-ubuntu@100.109.14.82}"
TAG="${RSP_IMAGE:-$(ssh "$J" "docker images rospider-jetson --format '{{.Tag}}' | sort -r | head -1" | sed 's/^/rospider-jetson:/')}"
POLICY="${POLICY:-policy_r1n}"
GAIT_POLICY="${GAIT_POLICY:-policy_v5p}"
case "$CMD" in
view|drive)
  if [ "$CMD" = drive ]; then RO=false; ARMED=true; else RO=true; ARMED=false; fi
  ssh "$J" "test -f ~/rsp_ws/policy/$POLICY/policy.onnx" || { echo "no ~/rsp_ws/policy/$POLICY on the Jetson"; exit 1; }
  GAIT_ARG=""
  if ssh "$J" "test -f ~/rsp_ws/policy/$GAIT_POLICY/policy.onnx"; then GAIT_ARG="gait_policy_dir:=/policy/$GAIT_POLICY"
  else echo "no ~/rsp_ws/policy/$GAIT_POLICY on the Jetson: no 새 보행 button"; fi
  ssh "$J" 'systemctl is-active --quiet start_app_node.service' && { echo "vendor autostart is running (holds /dev/rrc): not starting"; exit 1; }
  # the vendor button_scan.service (wifi_manager/button_scan.py, always on) keeps the port open but never
  # reads it (SDK Board() without enable_reception) and writes only a buzzer beep when its KEY1/KEY2 is held;
  # the vendor's own stack runs next to it the same way, so it does not count as "in use" (12/06)
  BUSY=$(ssh "$J" 'for p in $(fuser /dev/ttyACM0 2>/dev/null); do c=$(tr "\0" " " < /proc/$p/cmdline); case "$c" in *wifi_manager/button_scan.py*) ;; *) echo "$p $c";; esac; done')
  [ -n "$BUSY" ] && { echo "/dev/rrc is in use: not starting"; echo "$BUSY"; exit 1; }
  # UDP-only DDS in the container: data from the vendor's sensor drivers on the host (user ubuntu) does not
  # arrive over shared memory in a root container (docker/jetson/fastdds_udp.xml, 12/06)
  scp -q "$(dirname "$0")/fastdds_udp.xml" "$J:rsp_ws/run/fastdds_udp.xml" || exit 1
  ssh "$J" "docker rm -f rsp >/dev/null 2>&1; docker run -d --name rsp --net host --ipc host --device /dev/rrc:/dev/rrc \
    -v \$HOME/rsp_ws/policy:/policy:ro -v \$HOME/rsp_ws/run/fastdds_udp.xml:/fastdds_udp.xml:ro \
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/fastdds_udp.xml \
    $TAG bash -c 'ros2 launch rsp_hw hw.launch.py readonly:=$RO read_positions:=cycle & \
                  ros2 launch rsp_bringup board.launch.py teleop:=none dashboard:=true \
                    policy_dir:=/policy/$POLICY $GAIT_ARG legs_armed:=$ARMED; wait'" || exit 1
  echo "started $TAG as container rsp ($CMD: servos $([ $CMD = drive ] && echo DRIVEN || echo 'not written'), $POLICY${GAIT_ARG:+, 새 보행 $GAIT_POLICY}). Page: http://${J#*@}:8080"
  ;;
sensors)
  ssh "$J" 'mkdir -p ~/rsp_ws/run; cd ~/rsp_ws/run
    for s in "camera:peripherals depth_camera.launch.py" "lidar:peripherals lidar.launch.py"; do
      n=${s%%:*}; l=${s#*:}
      if [ -f sensor_$n.pid ] && kill -0 $(cat sensor_$n.pid) 2>/dev/null; then echo "$n already running"; continue; fi
      setsid nohup zsh -ic "ros2 launch $l" > sensor_$n.log 2>&1 < /dev/null &
      echo $! > sensor_$n.pid; echo "$n started (pid $!)"
    done' ;;
stop)
  ssh "$J" "docker rm -f rsp" 2>&1
  ssh "$J" 'cd ~/rsp_ws/run 2>/dev/null && for f in sensor_*.pid; do [ -f "$f" ] || continue
      kill -INT -- -$(cat $f) 2>/dev/null && echo "stopped ${f%.pid}"; rm -f "$f"; done' ;;
logs) ssh "$J" "docker logs --tail 60 rsp" ;;
*) sed -n 2,24p "$0"; exit 1 ;;
esac
