#!/bin/bash
# fake board + rsp_hw + weld_run --sit-now through weld_ros (normal, then e-stop midway)
# docker run --rm -v ~/project/rospider:/home/dev/rospider:ro -v <dir with weld_ros.py, choi_ros.py, rosboard.py and deploy/>:/t rospider-env:ros bash /t/weld_ros_fake.sh
source /opt/ros/humble/setup.bash
source /home/dev/rospider/ws/install/setup.bash 2>/dev/null
export PYTHONPATH=/home/dev/rospider/src/rsp_hw:$PYTHONPATH
export ROS_DOMAIN_ID=77
cd /tmp
python3 -m rsp_hw.fake_board --link /tmp/rrc > /tmp/fake.log 2>&1 &
sleep 1
python3 -c "import sys; from rsp_hw.hw_node import main; sys.exit(main())" --ros-args -p device:=/tmp/rrc -p read_positions:=cycle > /tmp/hw.log 2>&1 &
sleep 4
mkdir -p /tmp/wl
python3 - <<'EOF'
import json
json.dump({"time": "test", "logd": "-", "lying": {str(i): (420 if i % 3 == 2 else 560) for i in range(1, 19)},
           "arm_init": [450, 700, 300]}, open("/tmp/wl/stay_pose.json", "w"))
EOF
echo "== 1. sit-now, normal"
timeout 120 python3 /t/weld_ros.py --deploy /t/deploy -- --policy policy/weld_A.npz --armed --sit-now --yes --log-dir /tmp/wl 2>&1 | grep -v "rcl.logging_rosout"
echo "rc=${PIPESTATUS[0]}"
python3 - <<'EOF'
import rclpy, time
from rclpy.node import Node
from ros_robot_controller_msgs.srv import GetBusServoState
from ros_robot_controller_msgs.msg import GetBusServoCmd
rclpy.init(); n = Node("chk"); c = n.create_client(GetBusServoState, "/ros_robot_controller/bus_servo/get_state"); c.wait_for_service(5)
r = GetBusServoState.Request(); r.cmd = [GetBusServoCmd(id=i, get_position=1, get_torque_state=1) for i in (1, 2, 19, 21, 22)]
f = c.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=5)
print("after: " + " ".join(f"{i}={list(s.position)}/t{list(s.enable_torque)}" for i, s in zip((1, 2, 19, 21, 22), f.result().state)))
EOF
echo "== 2. sit-now, page e-stop after 2 s"
( sleep 2.5; ros2 topic pub --once /rsp/stop std_msgs/msg/Bool "{data: true}" >/dev/null 2>&1 ) &
timeout 120 python3 /t/weld_ros.py --deploy /t/deploy -- --policy policy/weld_A.npz --armed --sit-now --yes --log-dir /tmp/wl 2>&1 | grep -v "rcl.logging_rosout"
echo "rc=${PIPESTATUS[0]}"
echo "== 3. sit-now, another program commands a leg after 2 s"
( sleep 2.5; ros2 topic pub --once /servo_controller servo_controller_msgs/msg/ServosPosition "{duration: 0.2, position_unit: pulse, position: [{id: 1, position: 500.0}]}" >/dev/null 2>&1 ) &
timeout 120 python3 /t/weld_ros.py --deploy /t/deploy -- --policy policy/weld_A.npz --armed --sit-now --yes --log-dir /tmp/wl 2>&1 | grep -v "rcl.logging_rosout"
echo "rc=${PIPESTATUS[0]}"
echo "== hw log"; tail -6 /tmp/hw.log
