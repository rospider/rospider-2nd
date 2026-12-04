"""Odometry fusion, localization and Nav2: the part of the navigation stack that is the same in
the simulator (room_nav.launch.py) and on the robot (robot_nav.launch.py).

  EKF          robot_localization: leg odometry + IMU yaw rate -> TF odom -> base_footprint
  map          empty: slam_toolbox builds the map while driving
               a map yaml: map_server + AMCL localize in it (give /initialpose)
  Nav2         planner, controller, behaviors, BT navigator (config/nav2_room.yaml)

Inputs, all in namespace `ns` [rsp]: scan (levelled, rsp_scan_level), imu, leg_odom.
Output: Nav2's velocity command on `cmd_vel` [/cmd_vel].
Arguments: use_sim_time [false], map, slam_extra (a file in rsp_nav/config), nav_params, ns, cmd_vel.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

NAV = get_package_share_directory("rsp_nav")
BRINGUP = get_package_share_directory("rsp_bringup")
ODOM = get_package_share_directory("rsp_odom")
SLAM = get_package_share_directory("slam_toolbox")


def _setup(context):
    cfg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    ns, nav_yaml, saved_map = cfg("ns"), cfg("nav_params"), cfg("map")
    sim = {"use_sim_time": cfg("use_sim_time").lower() == "true"}
    cmd = [("cmd_vel", cfg("cmd_vel"))]
    if saved_map:
        localization = [
            Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
                 parameters=[{"yaml_filename": saved_map}, sim]),
            Node(package="nav2_amcl", executable="amcl", name="amcl", output="screen", parameters=[nav_yaml, sim]),
            Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_localization",
                 output="screen", parameters=[sim, {"autostart": True, "bond_timeout": 10.0, "node_names": ["map_server", "amcl"]}]),
        ]
    else:
        localization = [
            Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox", output="screen",
                 parameters=[os.path.join(SLAM, "config", "mapper_params_online_async.yaml"),
                             os.path.join(BRINGUP, "config", "slam_room.yaml"),
                             *([os.path.join(NAV, "config", cfg("slam_extra"))] if cfg("slam_extra") else []), sim]),
        ]
    return [
        Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node", output="screen",
             parameters=[os.path.join(ODOM, "config", "ekf.yaml"),
                         *([os.path.join(ODOM, "config", "ekf_imu_yaw.yaml")] if cfg("ekf_imu_yaw").lower() == "true" else []), sim],
             remappings=[("/leg_odom", f"/{ns}/leg_odom"), ("/imu", f"/{ns}/imu")]),
        *localization,
        Node(package="nav2_controller", executable="controller_server", output="screen", parameters=[nav_yaml, sim], remappings=cmd),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen", parameters=[nav_yaml, sim]),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", output="screen",
             parameters=[nav_yaml, sim], remappings=cmd),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="screen", parameters=[nav_yaml, sim]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation", output="screen",
             parameters=[sim, {"autostart": True, "bond_timeout": 10.0,
                               "node_names": ["controller_server", "planner_server", "behavior_server", "bt_navigator"]}]),
    ]


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg("use_sim_time", default_value="false"),
        arg("map", default_value="", description="a saved map (yaml): localize with AMCL instead of mapping"),
        arg("slam_extra", default_value="", description="a file in rsp_nav/config with more slam_toolbox parameters"),
        arg("nav_params", default_value=os.path.join(NAV, "config", "nav2_room.yaml")),
        arg("ns", default_value="rsp"),
        arg("ekf_imu_yaw", default_value="false", description="true: rsp_odom/config/ekf_imu_yaw.yaml on top (simulator only)"),
        arg("cmd_vel", default_value="/cmd_vel"),
        OpaqueFunction(function=_setup),
    ])
