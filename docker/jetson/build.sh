#!/usr/bin/env bash
# Build the Jetson image (arm64) on the development PC and save it as a file to carry over
# (final-plan.md 4.3: build on the PC, not on the Jetson; the Jetson has no internet).
#
#   docker/jetson/build.sh [vendor driver dir, default local/reference/jetson-2026-11-24/home/ros2_ws/src/driver]
#
# Needs arm64 emulation on the PC once per boot (registers qemu with the kernel; a reboot removes it):
#   docker run --privileged --rm tonistiigi/binfmt --install arm64
# Output: image rospider-jetson:<date> in the local docker, and data/outputs/board/rospider-jetson_<date>.tar.gz
# On the Jetson: gunzip -c rospider-jetson_<date>.tar.gz | docker load   (nothing else on the Jetson changes)
# The vendor message packages (Hiwonder material) go into the image only, never into git.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
DRV="${1:-local/reference/jetson-2026-11-24/home/ros2_ws/src/driver}"
TAG="rospider-jetson:$(date +%Y%m%d)"
CTX="data/build/jetson_ctx"
OUT="data/outputs/board/rospider-jetson_$(date +%Y%m%d).tar.gz"

[ -e /proc/sys/fs/binfmt_misc/qemu-aarch64 ] || {
  echo "no arm64 emulation: docker run --privileged --rm tonistiigi/binfmt --install arm64" >&2; exit 1; }
for m in servo_controller_msgs ros_robot_controller_msgs; do
  [ -f "$DRV/$m/package.xml" ] || { echo "missing $DRV/$m" >&2; exit 1; }
done

rm -rf "$CTX"; mkdir -p "$CTX/src" "$CTX/vendor_msgs"
for p in src/rsp_*; do
  rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .pytest_cache "$p" "$CTX/src/"
done
cp -r "$DRV/servo_controller_msgs" "$DRV/ros_robot_controller_msgs" "$CTX/vendor_msgs/"
cp docker/jetson/Dockerfile docker/jetson/entrypoint.sh "$CTX/"
echo "[build] $(date '+%F %T') $TAG, commit $(git rev-parse --short HEAD)$(git diff --quiet || echo ' + local changes')"

docker buildx build --platform linux/arm64 --load -t "$TAG" \
  --label "rsp.commit=$(git rev-parse --short HEAD)" "$CTX"

# a quick look inside under emulation: our packages are found and the tests that need no hardware pass
docker run --rm --platform linux/arm64 "$TAG" bash -c '
  uname -m; ros2 pkg list | grep -c "^rsp_" | sed "s/^/rsp packages: /"
  python3 -c "import onnxruntime as o; print(\"onnxruntime\", o.__version__)"
  for p in slam_toolbox robot_localization nav2_bringup servo_controller_msgs ros_robot_controller_msgs; do
    ros2 pkg prefix $p >/dev/null 2>&1 && echo "ok      $p" || echo "MISSING $p"; done
  cd /opt/rsp_ws/src && for t in rsp_scan_level rsp_odom rsp_policy_runner rsp_arm rsp_teleop rsp_nav rsp_dashboard rsp_hw; do
    echo -n "test $t: "; python3 -m pytest -q -p no:cacheprovider $t/test 2>&1 | tail -1; done'

mkdir -p "$(dirname "$OUT")"
docker save "$TAG" | gzip -1 > "$OUT"
ls -la "$OUT"
echo "[build] done $(date '+%F %T')"
