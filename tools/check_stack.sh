#!/usr/bin/env bash
# Starts the whole stack against the stand-in robot (no hardware, no simulator) and reports
# which nodes came up and the rate of every stream. Run inside the ROS container:
#
#   ./rospider shell "bash /home/dev/rospider/tools/check_stack.sh <policy folder> [launch arguments...]"
#   e.g. ... check_stack.sh /home/dev/rospider/data/outputs/hz18/policy
#
# Output: data/tmp/check_stack/ (launch.log, nodes.txt, rates.yaml, imu.txt). Exit code 1 if a
# stream that must exist is missing. The runner needs onnxruntime, which the ROS image does not
# have; it is installed once into ws/pydeps (not into the image).
set +u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
POLICY="${1:?policy folder (policy.onnx + policy.json)}"; shift
[ -d ws/pydeps/onnxruntime ] || python3 -m pip install -q --target ws/pydeps onnxruntime
export PYTHONPATH="$ROOT/ws/pydeps:${PYTHONPATH:-}"
source ws/install/setup.bash
OUT=data/tmp/check_stack; rm -rf $OUT; mkdir -p $OUT
ros2 launch rsp_bringup robot.launch.py fake:=true policy_dir:="$POLICY" "$@" > $OUT/launch.log 2>&1 &
LAUNCH=$!
sleep 12
ros2 node list > $OUT/nodes.txt 2>&1
ros2 param set /rsp/runner enabled true > /dev/null 2>&1     # the bridge stays unarmed: nothing is commanded
RATE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]+'/policy.json'))['policy_rate_hz'])" "$POLICY")
ros2 run rsp_sensors sensor_monitor --ros-args -r __node:=check_stack -p report:=$OUT/rates.yaml -p report_after:=8.0 \
  -p streams:="['imu|/rsp/imu|sensor_msgs/msg/Imu|0','joint_states|/rsp/joint_states|sensor_msgs/msg/JointState|0','battery|/rsp/battery|sensor_msgs/msg/BatteryState|0','scan|/rsp/scan|sensor_msgs/msg/LaserScan|0','front_scan|/rsp/front_scan|std_msgs/msg/Float32MultiArray|0','joint_targets|/rsp/joint_targets|sensor_msgs/msg/JointState|$RATE','servo_preview|/rsp/servo_preview|sensor_msgs/msg/JointState|$RATE','leg_odom|/rsp/leg_odom|nav_msgs/msg/Odometry|0','servo_command (must stay silent)|/servo_controller|servo_controller_msgs/msg/ServosPosition|0']" > $OUT/monitor.log 2>&1 &
MON=$!
timeout 8 ros2 topic echo --once /rsp/imu > $OUT/imu.txt 2>&1
wait $MON
kill -INT $LAUNCH; sleep 2; kill $LAUNCH 2>/dev/null
python3 - "$OUT/rates.yaml" <<'PY'
import sys, yaml
r = yaml.safe_load(open(sys.argv[1]))
bad = 0
for name, s in r.items():
    silent = "must stay silent" in name
    ok = (s["count"] == 0) if silent else (s["count"] > 0 and "expected" not in s["status"])
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} {s['status']:28s} frame={s['frame_id']!r}")
sys.exit(1 if bad else 0)
PY
