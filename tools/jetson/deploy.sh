#!/usr/bin/env bash
# Put our packages and a policy on the Jetson and build them there (docs/design/board-plan.md 6).
# Adds to ~/rsp_ws only; the vendor workspace, configs and services are not touched
# (`rm -rf ~/rsp_ws` undoes everything). It moves nothing on the robot.
#
#   tools/jetson/deploy.sh [policy dir, default data/outputs/board/policy_r1] [ssh target, default ubuntu@192.168.55.1]
#
# Steps: copy src packages and the policy (rsync), build with colcon on the Jetson on top of the
# vendor workspace (its .zshrc sources ROS and the vendor packages), run the tests that need no
# hardware, list what is missing (Nav2 plugins, slam_toolbox, robot_localization, onnxruntime).
# Output on the PC: data/outputs/board/deploy_<date>.log
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POLICY="${1:-data/outputs/board/policy_r1}"
J="${2:-ubuntu@192.168.55.1}"
cd "$ROOT"
[ -f "$POLICY/policy.onnx" ] || { echo "no $POLICY/policy.onnx" >&2; exit 1; }
LOG="data/outputs/board/deploy_$(date +%F_%H%M).log"
mkdir -p data/outputs/board
exec > >(tee "$LOG") 2>&1
echo "[deploy] $(date '+%F %T') to $J, policy $POLICY, commit $(git rev-parse --short HEAD)$(git diff --quiet || echo ' + local changes')"
ssh -o ConnectTimeout=5 "$J" true || { echo "[deploy] cannot reach $J"; exit 1; }

PKGS="rsp_description rsp_sensors rsp_scan_level rsp_odom rsp_policy_runner rsp_bringup rsp_nav rsp_sim_io rsp_arm rsp_teleop rsp_dashboard rsp_hw"
ssh "$J" "mkdir -p ~/rsp_ws/src ~/rsp_ws/policy"
# --delete only inside our own folders
for p in $PKGS; do
  rsync -a --delete --exclude __pycache__ --exclude '*.pyc' "src/$p" "$J:~/rsp_ws/src/" || exit 1
done
rsync -a --delete "$POLICY" "$J:~/rsp_ws/policy/" || exit 1

ssh "$J" 'zsh -ic "
cd ~/rsp_ws && colcon build --symlink-install 2>&1 | tail -5
source ~/rsp_ws/install/setup.zsh
echo [deploy] tests without hardware
for t in rsp_scan_level rsp_odom rsp_policy_runner rsp_arm rsp_teleop rsp_nav rsp_dashboard rsp_hw; do echo -n \"  \$t: \"; python3 -m pytest -q src/\$t/test 2>&1 | tail -1; done
echo [deploy] packages the launch files use
for p in slam_toolbox robot_localization nav2_bringup nav2_amcl nav2_rotation_shim_controller nav2_regulated_pure_pursuit_controller servo_controller_msgs; do
  ros2 pkg prefix \$p >/dev/null 2>&1 && echo \"  ok      \$p\" || echo \"  MISSING \$p\"
done
python3 -c \"import onnxruntime as o; print(\\\"  ok      onnxruntime\\\", o.__version__)\" 2>/dev/null || echo \"  MISSING onnxruntime\"
"'
echo "[deploy] done. Next: docs/design/board-plan.md 6 (stop the vendor autostart only with the user's go-ahead)."
