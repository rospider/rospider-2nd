#!/usr/bin/env bash
# Arm-only YOLO scan (tools/jetson/arm_yolo_scan.py): arm joint1 turns left and right from where it is, YOLO on
# the arm camera at each step. **Moves the arm: only on the user's go-ahead.** Legs and laser are not commanded.
# Needs the `rsp` container in drive mode (docker/jetson/run.sh drive) and the camera (run.sh sensors).
#
#   tools/jetson/arm_yolo_scan.sh [arm_yolo_scan.py options...]     e.g. --offsets 0,-40,0,40,0
#
# Output: JSON lines on screen and in data/outputs/arm_scan/scan_<time>.jsonl, annotated pictures in
# data/outputs/arm_scan/scan_<time>/. Ctrl+C: joint1 goes back to where it started.
set -uo pipefail
cd "$(dirname "$0")/../.."
J="${J:-ubuntu@100.109.14.82}"
TS=$(date +%m%d_%H%M%S)
OUT=data/outputs/arm_scan
mkdir -p "$OUT/scan_$TS"
MODEL="${SEAM_MODEL:-data/outputs/weld/yolo/jigseam3/weights/best.onnx}"
[ -f "$MODEL" ] || { echo "no seam model $MODEL"; exit 1; }
ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp' || { echo "no rsp container on $J"; exit 1; }
tar --exclude=__pycache__ --transform 's|^best\.onnx$|seam.onnx|;s|^[^/]*\.onnx$|seam.onnx|' -cf - \
    -C src/rsp_arm rsp_arm -C ../rsp_description/config servos_arm.yaml \
    -C ../../../tools/jetson weld_follow.py arm_yolo_scan.py -C "$(cd "$(dirname "$MODEL")" && pwd)" "$(basename "$MODEL")" \
  | ssh "$J" 'docker exec -i rsp bash -c "rm -rf /tmp/armscan && mkdir -p /tmp/armscan && tar -xf - -C /tmp/armscan"' || exit 1
TT=""; [ -t 0 ] && TT="-t"
ssh $TT "$J" "docker exec ${TT:+-it} rsp bash -c 'source /opt/ros/humble/setup.bash; source /opt/rsp_ws/install/setup.bash; \
  cd /tmp/armscan; PYTHONPATH=/tmp/armscan:\$PYTHONPATH python3 arm_yolo_scan.py $*'" | tee "$OUT/scan_$TS.jsonl"
ssh "$J" 'docker exec rsp tar -cf - -C /tmp/armscan/shots .' | tar -xf - -C "$OUT/scan_$TS" && ls "$OUT/scan_$TS"
