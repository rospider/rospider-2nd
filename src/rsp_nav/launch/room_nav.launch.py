"""Autonomous driving in the simulated room, live (docs/design/nav-plan.md).

  first, in the Isaac container:  ./rospider rl rl/scripts/sim_live.py --ckpt <.pt> [--out ...] [--video ...]
  then:  ros2 launch rsp_nav room_nav.launch.py out:=<prefix> [visit:=true] [real:=true]

  sim_bridge   simulator packets -> scan_raw, imu, joint_states, gait_phase; /cmd_vel -> simulator
  scan_level, leg_odom                            as in rsp_bringup room_slam.launch.py
  nav_stack.launch.py   EKF, slam_toolbox or map_server + AMCL, Nav2: the same file the robot uses
  visit_places goes through config/places_room.yaml and writes <out>_places.csv, <out>_trace.csv;
               the launch ends when it is done (visit:=false: Nav2 waits for goals from outside)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

NAV = get_package_share_directory("rsp_nav")
BRINGUP = get_package_share_directory("rsp_bringup")
DESC = get_package_share_directory("rsp_description")
SLAM = get_package_share_directory("slam_toolbox")
ODOM = get_package_share_directory("rsp_odom")


def _setup(context):
    cfg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    ns = "rsp"
    real = cfg("real").lower() == "true"     # sim_live.py --real: the scan as the robot's driver sends it
    nav_yaml = os.path.join(NAV, "config", "nav2_room.yaml")
    sim = {"use_sim_time": True}             # sim_bridge publishes /clock (simulator time); it keeps the wall clock itself
    saved_map = cfg("map")                   # "" = build the map while driving; a map yaml = localize in it (AMCL)
    nodes = [
        Node(package="rsp_sim_io", executable="sim_bridge", name="sim_bridge", namespace=ns, output="screen",
             parameters=[{"scan_every": 1 if real else 2}], on_exit=EmitEvent(event=Shutdown())),
        Node(package="rsp_scan_level", executable="scan_level", name="scan_level", namespace=ns, output="screen",
             parameters=[{"stamp_is_end": real, "beams_reversed": real, "height_from_tf": True,
                          "deskew_yaw": cfg("deskew").lower() == "true"}, sim],
             remappings=[("scan_in", "scan_raw")], on_exit=EmitEvent(event=Shutdown())),
        Node(package="rsp_odom", executable="leg_odom", name="leg_odom", namespace=ns, output="screen",
             parameters=[{"urdf": os.path.join(DESC, "urdf", "rospider_walk.urdf"), "rate_hz": 18.18, "publish_tf": True}, sim]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(NAV, "launch", "nav_stack.launch.py")),
            launch_arguments={"use_sim_time": "true", "map": saved_map, "slam_extra": cfg("slam_extra"), "ns": ns}.items()),
    ]
    if cfg("visit").lower() == "true":
        visit = Node(package="rsp_nav", executable="visit_places", name="visit_places", namespace=ns, output="screen",
                     parameters=[os.path.join(NAV, "config", cfg("places")),
                                 {"out": cfg("out"), "save_map": cfg("save_map"), "visit_list": cfg("visit_list"),
                                  "map_origin_file": saved_map.replace(".yaml", "_origin.txt") if saved_map else "",
                                  "init_error": [float(v) for v in cfg("init_error").split(",")],
                                  "use_truth": cfg("truth").lower() == "true", "start_place": cfg("start")}, sim])
        nodes += [visit, RegisterEventHandler(OnProcessExit(target_action=visit, on_exit=[EmitEvent(event=Shutdown())]))]
    return nodes


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg("out", default_value="/tmp/room_nav"),
        arg("visit", default_value="true"),
        arg("map", default_value="", description="a saved map (yaml): localize with AMCL instead of mapping"),
        arg("save_map", default_value="", description="save the map here (no extension) after the last place"),
        arg("init_error", default_value="0,0,0", description="with map: error of the given initial pose, m,m,deg"),
        arg("visit_list", default_value="", description="places to visit, a,b,c, in place of the file's `visit`"),
        arg("slam_extra", default_value="", description="file in rsp_nav/config with more slam_toolbox parameters"),
        arg("places", default_value="places_room.yaml", description="file in rsp_nav/config"),
        arg("deskew", default_value="true", description="scan_level deskew_yaw"),
        arg("real", default_value="false", description="true with sim_live.py --real"),
        arg("truth", default_value="true", description="false: as on the robot, the first pose is the place `start`, not the true pose"),
        arg("start", default_value="home"),
        OpaqueFunction(function=_setup),
    ])
