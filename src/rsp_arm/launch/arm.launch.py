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
Arguments: namespace [rsp/arm], arm_params [config/arm.yaml; not "params", which robot.launch.py declares in the same launch], armed [false], urdf, servo_map,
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
    files = {"urdf": c("urdf"), "servo_map": c("servo_map")}
    return LaunchDescription([
        arg("namespace", default_value="rsp/arm"),
        arg("arm_params", default_value=os.path.join(SHARE, "config", "arm.yaml")),
        arg("armed", default_value="false"),
        arg("urdf", default_value=os.path.join(DESC, "urdf", "rospider.urdf")),
        arg("servo_map", default_value=os.path.join(DESC, "config", "servos_arm.yaml")),
        arg("joint_states", default_value="/controller_manager/joint_states"),
        arg("depth", default_value="/depth_cam/depth/image_raw"),
        arg("camera_info", default_value="/depth_cam/depth/camera_info"),
        arg("servo_command", default_value="/servo_controller"),
        Node(package="rsp_arm", executable="arm", name="arm", namespace=c("namespace"), output="screen",
             parameters=[c("arm_params")], remappings=[("joint_states", c("joint_states"))]),
        Node(package="rsp_arm", executable="seam", name="seam", namespace=c("namespace"), output="screen",
             parameters=[c("arm_params"), files],
             remappings=[("joint_states", c("joint_states")), ("depth", c("depth")), ("camera_info", c("camera_info"))]),
        Node(package="rsp_policy_runner", executable="servo_bridge", name="arm_servo_bridge", namespace=c("namespace"),
             output="screen",
             parameters=[c("arm_params"), files, {"armed": ParameterValue(c("armed"), value_type=bool)}],
             remappings=[("joint_states", c("joint_states")), ("servo_command", c("servo_command"))]),
    ])
