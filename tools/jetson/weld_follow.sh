#!/usr/bin/env bash
# Laser seam following on the robot, from the PC (docs/design/final-plan.md 8.30, 12/17).
# **Moves the arm and switches the laser: only on the user's go-ahead.** Needs drive mode with the legs standing
# (docker/jetson/run.sh drive, then 기본자세) and the camera driver (docker/jetson/run.sh sensors).
#
#   tools/jetson/weld_follow.sh [--record] [weld_follow.py options...]
#   e.g.  tools/jetson/weld_follow.sh --plan_only              look, detect, plan; nothing moves (arm at the view pose)
#         tools/jetson/weld_follow.sh --record --dist 0.10      the whole pass, recorded
#         J=ubuntu@192.168.55.1 tools/jetson/weld_follow.sh ...  over the USB cable
#
# What it does:
#   1. copies src/rsp_arm, the laser tool URDF (rospider_laser_v18), servos_arm.yaml and weld_follow.py into the
#      running `rsp` container (/tmp/weld): the image needs no rebuild for changes to them
#   2. --record: ros2 bag on the Jetson host for this run only (colour, depth, both camera_info, commanded and
#      measured joint states, /servo_controller), ~/rsp_ws/rec/weld_<time>; about 18 MB/s (12/17: 13 GB in 12 min)
#   3. runs weld_follow.py; its JSON lines are shown and kept in data/outputs/weld_real/run_<time>.jsonl
# Ctrl+C stops it: the laser goes off and the arm holds where it is.
set -uo pipefail
cd "$(dirname "$0")/../.."
J="${J:-ubuntu@100.109.14.82}"
REC=0
if [ "${1:-}" = "--record" ]; then REC=1; shift; fi
TS=$(date +%m%d_%H%M%S)
mkdir -p data/outputs/weld_real
LOG=data/outputs/weld_real/run_$TS.jsonl

ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp' || { echo "no rsp container on $J (docker/jetson/run.sh drive)"; exit 1; }
# the seam pose model for --measure yolo (SEAM_MODEL to use another), as /tmp/weld/seam.onnx
MODEL="${SEAM_MODEL:-data/outputs/weld/yolo/jigseam3/weights/best.onnx}"
[ -f "$MODEL" ] || { echo "no seam model $MODEL"; exit 1; }
tar --exclude=__pycache__ --transform 's|^best\.onnx$|seam.onnx|;s|^[^/]*\.onnx$|seam.onnx|' -cf - \
    -C src/rsp_arm rsp_arm -C ../rsp_description/urdf rospider_laser_v18.urdf -C ../config servos_arm.yaml \
    -C ../../../tools/jetson weld_follow.py -C "$(cd "$(dirname "$MODEL")" && pwd)" "$(basename "$MODEL")" \
  | ssh "$J" 'docker exec -i rsp bash -c "rm -rf /tmp/weld && mkdir -p /tmp/weld && tar -xf - -C /tmp/weld"' || exit 1

stop_rec() { [ "$REC" = 1 ] && ssh "$J" 'cd ~/rsp_ws/rec && P=$(cat weld_rec.pid 2>/dev/null) && kill -INT $P 2>/dev/null;
  for i in $(seq 1 20); do kill -0 $P 2>/dev/null || break; sleep 0.5; done; rm -f weld_rec.pid; du -sh '"weld_$TS"' 2>/dev/null'; }
if [ "$REC" = 1 ]; then
  ssh "$J" "mkdir -p ~/rsp_ws/rec; cd ~/rsp_ws/rec; df -h ~ | tail -1; setsid nohup bash -c 'source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10; exec ros2 bag record -o weld_$TS /depth_cam/rgb/image_raw /depth_cam/rgb/camera_info /depth_cam/depth/image_raw /depth_cam/depth/camera_info /controller_manager/joint_states /rsp/hw/joint_states_measured /servo_controller /imu /tf /tf_static' > weld_$TS.log 2>&1 < /dev/null & echo \$! > weld_rec.pid" || exit 1
  trap stop_rec EXIT
  sleep 3
fi

ssh -tt "$J" "docker exec -it rsp bash -c 'source /opt/ros/humble/setup.bash; source /opt/vendor_ws/install/setup.bash; \
  source /opt/rsp_ws/install/setup.bash; cd /tmp/weld; PYTHONPATH=/tmp/weld:\$PYTHONPATH python3 weld_follow.py \
  --urdf /tmp/weld/rospider_laser_v18.urdf --servos /tmp/weld/servos_arm.yaml $*'" | tr -d '\r' | tee "$LOG"
if ssh "$J" "docker exec rsp test -f /tmp/weld/looks.npz && docker cp rsp:/tmp/weld/looks.npz /tmp/weld_looks.npz"; then
  scp -q "$J":/tmp/weld_looks.npz "${LOG%.jsonl}_looks.npz" && echo "looks: ${LOG%.jsonl}_looks.npz"
fi
echo "log: $LOG"
