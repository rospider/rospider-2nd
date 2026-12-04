"""The arm on the real robot: motion (arm), seam / gap / pass plan (seam), and a second servo
bridge with the arm's servo table. docs/design/board-plan.md 4-5.

  ros2 launch rsp_arm arm.launch.py                 everything in dry run (servo_preview only)
  ros2 launch rsp_arm arm.launch.py armed:=true     the arm's pulses go to /servo_controller

  ros2 topic pub --once /rsp/arm/goal_pose std_msgs/String "{data: view_ahead}"
  ros2 service call /rsp/arm/seam/look std_srvs/srv/Trigger      (or detect, plan, execute)
  ros2 topic echo /rsp/arm/gap

Before: the vendor drivers are up (rsp_bringup vendor_drivers.launch.py): servo_controller takes
/servo_controller and publishes /controller_manager/joint_states (arm joints included, commanded
values). Topics are under /rsp/arm.
Arguments: lead_s [0.0: interpolation on the bus, arm_node], namespace [rsp/arm], arm_params [config/arm.yaml; not "params", which robot.launch.py declares in the same launch], armed [false], urdf, servo_map,
depth / camera_info / joint_states / servo_command (vendor topics).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

SHARE = get_package_share_directory("rsp_arm")
DESC = get_package_share_directory("rsp_description")


def generate_launch_description():
    c = LaunchConfiguration
    arg = DeclareLaunchArgument
    # tool: the end effector's tip in end_effector_link [m], for arm (lattice, tip_offset) and seam (plan). The seam
    # node refuses to plan with [0, 0, 0] (review 3: the laser tool would go into the plate). The laser tool v0 spot
    # 50 mm past the exit is [0.014, 0.0, 0.1271] (final-plan 8.5); v14's is not measured yet.
    files = {"urdf": c("urdf"), "servo_map": c("servo_map"), "tool": ParameterValue(c("tool"))}
    return LaunchDescription([
        arg("namespace", default_value="rsp/arm"),
        arg("tool", default_value="[0.0, 0.0, 0.0]", description="the tool tip in end_effector_link, e.g. '[0.014, 0.0, 0.1271]'"),
        arg("arm_params", default_value=os.path.join(SHARE, "config", "arm.yaml")),
        arg("armed", default_value="false"),
        arg("lead_s", default_value="0.0",
            description="arm targets sent this far ahead with this move time (board-plan.md 10); 0 = one tick"),
        arg("urdf", default_value=os.path.join(DESC, "urdf", "rospider.urdf")),
        arg("servo_map", default_value=os.path.join(DESC, "config", "servos_arm.yaml")),
        arg("joint_states", default_value="/controller_manager/joint_states"),
        arg("depth", default_value="/depth_cam/depth/image_raw"),
        arg("image", default_value="/depth_cam/rgb/image_raw", description="colour, for detector yolo / both (needs depth registered to it)"),
        arg("detector", default_value="depth", description="seam detector: depth | yolo | both (site-plan.md S5)"),
        arg("yolo_model", default_value="", description="ONNX of the seam keypoint model"),
        arg("camera_info", default_value="/depth_cam/depth/camera_info"),
        arg("servo_command", default_value="/servo_controller"),
        Node(package="rsp_arm", executable="arm", name="arm", namespace=c("namespace"), output="screen",
             parameters=[c("arm_params"), files, {"lead_s": ParameterValue(c("lead_s"), value_type=float)}],
             remappings=[("joint_states", c("joint_states"))]),
        Node(package="rsp_arm", executable="seam", name="seam", namespace=c("namespace"), output="screen",
             parameters=[c("arm_params"), files, {"detector": c("detector"), "yolo_model": c("yolo_model")}],
             remappings=[("joint_states", c("joint_states")), ("depth", c("depth")), ("camera_info", c("camera_info")),
                         ("image", c("image"))]),
        Node(package="rsp_policy_runner", executable="servo_bridge", name="arm_servo_bridge", namespace=c("namespace"),
             output="screen",
             parameters=[c("arm_params"), files, {"armed": ParameterValue(c("armed"), value_type=bool),
                                                 # the move time of every arm command = the lead (0 = one tick)
                                                 "duration": ParameterValue(c("lead_s"), value_type=float)}],
             remappings=[("joint_states", c("joint_states")), ("servo_command", c("servo_command"))]),
    ])
