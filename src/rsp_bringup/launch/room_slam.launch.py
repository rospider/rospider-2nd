"""SLAM on a simulator recording of a walk around a room (no robot, no live simulator).

  ros2 launch rsp_bringup room_slam.launch.py file:=<recording .npz> out:=<prefix> [odom:=legs|truth]

rsp_sim_io room_replay plays the recording (rl/scripts/record_room.py) as the sensor topics;
this starts the same nodes the robot would run on them:
  scan_level   lidar scan -> levelled scan /rsp/scan
  leg_odom     joint states + IMU + gait phase -> /rsp/leg_odom and TF base_footprint -> base_link
  ekf_node     leg odometry + gyro -> TF odom -> base_footprint       (odom:=legs)
  slam_toolbox /rsp/scan + odom -> map and TF map -> odom
With odom:=truth the replay publishes the true odom -> base_footprint -> base_link itself and
leg_odom and the EKF are left out: what SLAM does when the odometry is perfect.
The launch ends when the replay has written its files (out.csv, out_map.npz).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SHARE = get_package_share_directory("rsp_bringup")
DESC = get_package_share_directory("rsp_description")
SLAM = get_package_share_directory("slam_toolbox")
ODOM = get_package_share_directory("rsp_odom")


def _setup(context):
    cfg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    ns, legs = "rsp", cfg("odom") == "legs"
    replay = Node(package="rsp_sim_io", executable="room_replay", name="room_replay", namespace=ns, output="screen",
                  parameters=[{"file": cfg("file"), "out": cfg("out"), "odom": cfg("odom"), "joints": cfg("joints")}])
    nodes = [
        replay,
        Node(package="rsp_scan_level", executable="scan_level", name="scan_level", namespace=ns, output="screen",
             parameters=[{"stamp_is_end": False, "beams_reversed": False, "height_from_tf": True}],
             remappings=[("scan_in", "scan_raw")]),
        Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox", output="screen",
             parameters=[os.path.join(SLAM, "config", "mapper_params_online_async.yaml"),
                         os.path.join(SHARE, "config", "slam_room.yaml"),
                         {"do_loop_closing": cfg("loop_closing").lower() == "true"}]),
        RegisterEventHandler(OnProcessExit(target_action=replay, on_exit=[EmitEvent(event=Shutdown())])),
    ]
    if legs:
        nodes += [
            Node(package="rsp_odom", executable="leg_odom", name="leg_odom", namespace=ns, output="screen",
                 parameters=[{"urdf": os.path.join(DESC, "urdf", "rospider_walk.urdf"), "rate_hz": 18.18,
                              "publish_tf": True}]),
            Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node", output="screen",
                 parameters=[os.path.join(ODOM, "config", "ekf.yaml")],
                 remappings=[("/leg_odom", f"/{ns}/leg_odom"), ("/imu", f"/{ns}/imu")]),
        ]
    return nodes


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg("file"), arg("out", default_value="/tmp/room_slam"),
        arg("odom", default_value="legs", description="legs = leg odometry + EKF; truth = the simulator's pose"),
        arg("joints", default_value="sent", description="sent = joint targets (what the robot reports); true = true angles"),
        arg("loop_closing", default_value="true"),
        OpaqueFunction(function=_setup),
    ])
