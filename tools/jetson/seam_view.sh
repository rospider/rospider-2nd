#!/usr/bin/env bash
# Live YOLO seam view from the arm camera: http://<jetson>:8090 (tools/jetson/seam_view.py). Moves nothing.
#   J=ubuntu@<jetson> tools/jetson/seam_view.sh [start|host|stop]
# start: in the `rsp` container (docker/jetson/run.sh drive|view), CPU onnxruntime, about 0.6 s a picture.
# host (12/20): on the Jetson itself, with the host's ROS (vendor zsh setup) and its onnxruntime 1.22, which has
#   TensorRT: FP16 engine cached in ~/rsp_ws/seamview/trt (the first start builds it, minutes). Needs no container
#   and no /dev/rrc, only the camera (run.sh sensors). Files in ~/rsp_ws/seamview, log there in log.txt.
# SEAM_MODEL picks the model (default: jigseam3's ONNX, since 12/20). Start S = the seam's left end, end E = its right end.
set -u
cd "$(dirname "$0")/../.."
J="${J:-ubuntu@100.109.14.82}"
if [ "${1:-start}" = "stop" ]; then
  ssh "$J" 'docker exec rsp bash -c "pkill -f [s]eam_view.py; sleep 1; pkill -9 -f [s]eam_view.py" 2>/dev/null
            pkill -f "[r]sp_ws/seamview/seam_view.py"; sleep 1; pkill -9 -f "[r]sp_ws/seamview/seam_view.py"'; echo "stopped"
  exit 0
fi
MODEL="${SEAM_MODEL:-data/outputs/weld/yolo/jigseam3/weights/best.onnx}"
[ -f "$MODEL" ] || { echo "no seam model $MODEL"; exit 1; }
if [ "${1:-start}" = "host" ]; then
  tar --exclude=__pycache__ --transform 's|^[^/]*\.onnx$|seam.onnx|' -cf - -C src/rsp_arm rsp_arm \
      -C ../../tools/jetson seam_view.py -C "$(cd "$(dirname "$MODEL")" && pwd)" "$(basename "$MODEL")" \
    | ssh "$J" 'pkill -f "[r]sp_ws/seamview/seam_view.py"; sleep 1; pkill -9 -f "[r]sp_ws/seamview/seam_view.py"
        d=~/rsp_ws/seamview; mkdir -p $d/trt; rm -rf $d/rsp_arm; tar -xf - -C $d' || exit 1
  # the engine is cached per model file: a new seam.onnx (other bytes) builds a new engine next to the old one
  ssh "$J" 'cd ~/rsp_ws/seamview; setsid nohup zsh -ic "PYTHONPATH=$HOME/rsp_ws/seamview:\$PYTHONPATH python3 \
      $HOME/rsp_ws/seamview/seam_view.py --model $HOME/rsp_ws/seamview/seam.onnx --trt $HOME/rsp_ws/seamview/trt" \
      > log.txt 2>&1 < /dev/null & echo started pid $!'
  for i in $(seq 1 60); do
    sleep 5; ssh "$J" 'grep -q "seam view on port" ~/rsp_ws/seamview/log.txt' && break
    ssh "$J" 'pgrep -f "[r]sp_ws/seamview/seam_view.py" >/dev/null' || break
  done
  ssh "$J" 'tail -4 ~/rsp_ws/seamview/log.txt'
  echo "open: http://${J#*@}:8090"; exit 0
fi
ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp' || { echo "no rsp container on $J"; exit 1; }
tar --exclude=__pycache__ --transform 's|^[^/]*\.onnx$|seam.onnx|' -cf - -C src/rsp_arm rsp_arm \
    -C ../../tools/jetson seam_view.py -C "$(cd "$(dirname "$MODEL")" && pwd)" "$(basename "$MODEL")" \
  | ssh "$J" 'docker exec -i rsp bash -c "pkill -f [s]eam_view.py; sleep 1; pkill -9 -f [s]eam_view.py; rm -rf /tmp/seamview && mkdir -p /tmp/seamview && tar -xf - -C /tmp/seamview"' || exit 1
ssh "$J" "docker exec -d rsp bash -c 'source /opt/ros/humble/setup.bash; source /opt/rsp_ws/install/setup.bash; cd /tmp/seamview; \
  PYTHONPATH=/tmp/seamview:\$PYTHONPATH python3 seam_view.py > /tmp/seamview/log.txt 2>&1'"
sleep 6
ssh "$J" 'docker exec rsp tail -3 /tmp/seamview/log.txt'
echo "open: http://${J#*@}:8090"
