"""Our board driver and the IMU orientation filter: what vendor_drivers.launch.py starts from the vendor for
the board, so that the rest (robot.launch.py adapters, interfaces_robot.yaml) sees the same topics.

  ros2 launch rsp_hw hw.launch.py [readonly:=true] [device:=/dev/rrc] [read_positions:=startup|cycle|off]

  rsp_hw                 /ros_robot_controller/imu_raw, battery, joy; /servo_controller in;
                         /controller_manager/joint_states (src/rsp_hw/rsp_hw/hw_node.py)
  imu_filter_madgwick    /ros_robot_controller/imu_raw -> /imu with orientation, the vendor's settings
                         (peripherals imu_filter.launch.py: fixed_frame imu_link, no magnetometer, ENU,
                         no TF, orientation_stddev 0.05). The vendor's imu_calib step in between is left
                         out: its calibration file is not in this repository (rsp_sensors imu_adapter has
                         its own calibration parameters).
  robot_state_publisher  description:=true (default): TF from our URDF (rsp_description rospider.urdf:
                         base_footprint -> base_link -> imu_link, lidar_frame, legs), what the vendor's
                         rospider_description launch gives on the robot. Without it the sensor adapters wait
                         for TF base_link <- imu_link and /rsp/imu never comes (seen 12/06 in the Jetson
                         container, which has no vendor packages). description:=false when the vendor's runs.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    c = LaunchConfiguration
    with open(os.path.join(get_package_share_directory("rsp_description"), "urdf", "rospider.urdf")) as f:
        urdf = f.read()
    return LaunchDescription([
        DeclareLaunchArgument("readonly", default_value="false", description="true: nothing is written to the servos"),
        DeclareLaunchArgument("device", default_value="/dev/rrc"),
        DeclareLaunchArgument("read_positions", default_value="startup"),
        DeclareLaunchArgument("description", default_value="true", description="true: robot_state_publisher with our URDF"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             output="screen", condition=IfCondition(c("description")), parameters=[{"robot_description": urdf}],
             remappings=[("joint_states", "/controller_manager/joint_states")]),
        Node(package="rsp_hw", executable="hw", name="rsp_hw", output="screen",
             parameters=[{"readonly": c("readonly"), "device": c("device"), "read_positions": c("read_positions")}]),
        Node(package="imu_filter_madgwick", executable="imu_filter_madgwick_node", name="imu_filter", output="screen",
             parameters=[{"fixed_frame": "imu_link", "use_mag": False, "publish_tf": False, "world_frame": "enu",
                          "orientation_stddev": 0.05}],
             remappings=[("/imu/data_raw", "/ros_robot_controller/imu_raw"), ("/imu/data", "/imu")]),
    ])
