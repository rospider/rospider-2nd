#!/usr/bin/env bash
# Build the Jetson image ON THE JETSON (native arm64, its own internet), from the PC (12/06: the Jetson
# reaches the internet over the school Wi-Fi, docs/jetson/JETSON_WIFI.md; the PC cannot emulate arm64
# without a privileged step). Same Dockerfile and context as docker/jetson/build.sh.
#
#   docker/jetson/build_on_jetson.sh [ssh target, default ubuntu@100.109.14.82 (Tailscale)]
#
# On the Jetson it adds only: ~/rsp_ws/docker_ctx (the build context) and the image rospider-jetson:<date>
# (docker; `docker rmi` removes it). The vendor message packages are copied from the Jetson's own
# ~/ros2_ws/src/driver into the context (read only; Hiwonder material stays on the robot).
# Log: data/outputs/board/build_on_jetson_<date>.log
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
J="${1:-ubuntu@100.109.14.82}"
TAG="rospider-jetson:$(date +%Y%m%d)"
LOG="data/outputs/board/build_on_jetson_$(date +%F_%H%M).log"
mkdir -p data/outputs/board
exec > >(tee "$LOG") 2>&1
echo "[build] $(date '+%F %T') on $J, $TAG, commit $(git rev-parse --short HEAD)$(git diff --quiet || echo ' + local changes')"
ssh -o ConnectTimeout=8 "$J" true || { echo "[build] cannot reach $J"; exit 1; }

ssh "$J" "mkdir -p ~/rsp_ws/docker_ctx/src ~/rsp_ws/docker_ctx/vendor_msgs"
for p in src/rsp_*; do
  rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude .pytest_cache "$p" "$J:~/rsp_ws/docker_ctx/src/" || exit 1
done
rsync -a docker/jetson/Dockerfile docker/jetson/entrypoint.sh "$J:~/rsp_ws/docker_ctx/" || exit 1
ssh "$J" 'set -e; cd ~/rsp_ws/docker_ctx
  rm -rf vendor_msgs; mkdir vendor_msgs
  cp -r ~/ros2_ws/src/driver/servo_controller_msgs ~/ros2_ws/src/driver/ros_robot_controller_msgs vendor_msgs/
  ls src vendor_msgs | tr "\n" " "; echo' || exit 1

# --network host: the Jetson's kernel has no iptables "raw" table, so docker cannot make the bridge network
# for the build steps (12/06); the container runs on the host network anyway (run.sh)
ssh "$J" "cd ~/rsp_ws/docker_ctx && docker build --network host --progress=plain -t $TAG \
  --label rsp.commit=$(git rev-parse --short HEAD) . > build.log 2>&1; rc=\$?; tail -25 build.log; exit \$rc" \
  || { echo "[build] FAILED (~/rsp_ws/docker_ctx/build.log on the Jetson)"; exit 1; }

echo "[build] check inside the image"
ssh "$J" "docker run --rm --net host $TAG bash -c '
  uname -m; ros2 pkg list | grep -c \"^rsp_\" | sed \"s/^/rsp packages: /\"
  python3 -c \"import numpy, onnxruntime as o, cv2; print(\\\"numpy\\\", numpy.__version__, \\\"onnxruntime\\\", o.__version__, \\\"cv2\\\", cv2.__version__)\"
  for p in slam_toolbox robot_localization nav2_bringup imu_filter_madgwick servo_controller_msgs ros_robot_controller_msgs; do
    ros2 pkg prefix \$p >/dev/null 2>&1 && echo \"ok      \$p\" || echo \"MISSING \$p\"; done
  cd /opt/rsp_ws/src && for t in rsp_scan_level rsp_odom rsp_policy_runner rsp_arm rsp_teleop rsp_nav rsp_dashboard rsp_hw; do
    echo -n \"test \$t: \"; python3 -m pytest -q -p no:cacheprovider \$t/test 2>&1 | tail -1; done'"
ssh "$J" "docker images $TAG --format '{{.Repository}}:{{.Tag}} {{.Size}}'"
echo "[build] done $(date '+%F %T')"
