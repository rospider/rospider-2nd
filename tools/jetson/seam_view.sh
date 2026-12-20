#!/usr/bin/env bash
# Live YOLO seam view from the arm camera: http://<jetson>:8090 (tools/jetson/seam_view.py). Moves nothing.
#   J=ubuntu@<jetson> tools/jetson/seam_view.sh [start|stop]
# Needs the `rsp` container (docker/jetson/run.sh drive|view) and the camera (run.sh sensors).
# SEAM_MODEL picks the model (default: jigseam3's ONNX, since 12/20). Start S = the seam's left end, end E = its right end.
set -u
cd "$(dirname "$0")/../.."
J="${J:-ubuntu@100.109.14.82}"
if [ "${1:-start}" = "stop" ]; then
  ssh "$J" 'docker exec rsp bash -c "pkill -f [s]eam_view.py; sleep 1; pkill -9 -f [s]eam_view.py"'; echo "stopped"
  exit 0
fi
MODEL="${SEAM_MODEL:-data/outputs/weld/yolo/jigseam3/weights/best.onnx}"
[ -f "$MODEL" ] || { echo "no seam model $MODEL"; exit 1; }
ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp' || { echo "no rsp container on $J"; exit 1; }
tar --exclude=__pycache__ --transform 's|^[^/]*\.onnx$|seam.onnx|' -cf - -C src/rsp_arm rsp_arm \
    -C ../../tools/jetson seam_view.py -C "$(cd "$(dirname "$MODEL")" && pwd)" "$(basename "$MODEL")" \
  | ssh "$J" 'docker exec -i rsp bash -c "pkill -f [s]eam_view.py; sleep 1; pkill -9 -f [s]eam_view.py; rm -rf /tmp/seamview && mkdir -p /tmp/seamview && tar -xf - -C /tmp/seamview"' || exit 1
ssh "$J" "docker exec -d rsp bash -c 'source /opt/ros/humble/setup.bash; source /opt/rsp_ws/install/setup.bash; cd /tmp/seamview; \
  PYTHONPATH=/tmp/seamview:\$PYTHONPATH python3 seam_view.py > /tmp/seamview/log.txt 2>&1'"
sleep 6
ssh "$J" 'docker exec rsp tail -3 /tmp/seamview/log.txt'
echo "open: http://${J#*@}:8090"
