"""Starts ONLY the vendor's drivers on the real robot, in place of the vendor's bringup
(docs/design/robot-stack.md 3). Nothing of the vendor is changed: this file includes the vendor's
own launch files from the vendor workspace, which must be sourced first (~/ros2_ws, with the
vendor's environment: need_compile, DEPTH_CAMERA_TYPE, LIDAR_TYPE from ~/.zshrc).

Started                                                   gives
  ros_robot_controller  (board: servo bus, IMU, battery)  /ros_robot_controller/imu_raw, battery, bus servo services
  imu_filter            (imu_calib + Madgwick)            /imu
  servo_controller                                         /servo_controller in, /controller_manager/joint_states
  robot_description     (robot_state_publisher)           TF base_footprint -> base_link -> lidar_frame ...
  lidar                 (LD19 + range filter)             /scan_raw, /scan
  depth camera          (camera:=true)                    /depth_cam/...

NOT started, and why:
  ekf_filter_node, odom_publisher   they publish odom -> base_footprint from the vendor gait's command;
                                    our EKF (rsp_odom/config/ekf.yaml) owns that transform
  move_controller, init_pose        the vendor gait and the start-up action group 01: they move the legs
  joystick, app, rosbridge, web video, voice, arm kinematics, oled   not needed; 4 GB of memory and
                                    about half of every CPU core on 11/17

Before this: the vendor's autostart stack must be down (it holds /dev/rrc). Stopping it is a
change of the robot's running state and needs the user's go-ahead each time.

NOT RUN ON THE ROBOT YET (11/24). Written from the copy of the vendor source in
local/archive/hiwonder-rospider; package and file names have to be checked on the robot first
(robot-stack.md 6, check 2).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _vendor(package: str, launch_file: str, **arguments):
    path = os.path.join(get_package_share_directory(package), "launch", launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=arguments.items())


def generate_launch_description():
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("peripherals"), "launch", "depth_camera.launch.py")),
        condition=IfCondition(LaunchConfiguration("camera")))
    return LaunchDescription([
        DeclareLaunchArgument("camera", default_value="false", description="depth camera: needed by a policy with the front height map"),
        _vendor("ros_robot_controller", "ros_robot_controller.launch.py"),
        _vendor("peripherals", "imu_filter.launch.py"),
        _vendor("servo_controller", "servo_controller.launch.py", base_frame="base_footprint"),
        _vendor("rospider_description", "robot_description.launch.py", use_gui="false", use_rviz="false", use_sim_time="false"),
        _vendor("peripherals", "lidar.launch.py"),
        camera,
    ])
