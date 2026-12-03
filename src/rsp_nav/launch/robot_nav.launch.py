"""Navigation on the real robot: our sensor layer and walking policy (rsp_bringup
robot.launch.py), the command gate, and the navigation stack that was tried in the simulator
(nav_stack.launch.py). docs/design/robot-stack.md has the node table and the order of the tests.

  before:  the vendor's drivers are up (rsp_bringup vendor_drivers.launch.py; the vendor's own
           bringup must NOT run: its EKF publishes odom -> base_footprint too)
  ros2 launch rsp_nav robot_nav.launch.py policy_dir:=<export>                     map while driving
  ros2 launch rsp_nav robot_nav.launch.py policy_dir:=<export> map:=<map yaml>     localize in a saved map
  ... places:=<file> start:=home visit_list:=a,b,c    also drive through places (visit_places)
  ... fake:=true                                      with the stand-in instead of a robot (no hardware)

Nothing here moves the robot by itself: the runner starts with enabled false and the servo bridge
with armed false (rsp_bringup config/robot.yaml). Nav2 can send commands, the legs do not move
until both are switched on on purpose.

NOT RUN ON THE ROBOT YET (11/24); with fake:=true it was started in the ROS container.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

NAV = get_package_share_directory("rsp_nav")
BRINGUP = get_package_share_directory("rsp_bringup")


def _setup(context):
    cfg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    ns = "rsp"
    saved_map = cfg("map")
    nodes = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(BRINGUP, "launch", "robot.launch.py")),
            launch_arguments={"namespace": ns, "policy_dir": cfg("policy_dir"), "front_scan": cfg("front_scan"),
                              "fake": cfg("fake")}.items()),
        Node(package="rsp_nav", executable="cmd_gate", name="cmd_gate", namespace=ns, output="screen"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(NAV, "launch", "nav_stack.launch.py")),
            launch_arguments={"map": saved_map, "ns": ns, "cmd_vel": "/cmd_vel"}.items()),
    ]
    if cfg("places"):
        nodes.append(Node(
            package="rsp_nav", executable="visit_places", name="visit_places", namespace=ns, output="screen",
            parameters=[os.path.join(NAV, "config", cfg("places")),
                        {"use_truth": False, "start_place": cfg("start"), "out": cfg("out"), "save_map": cfg("save_map"),
                         "visit_list": cfg("visit_list"),
                         "map_origin_file": saved_map.replace(".yaml", "_origin.txt") if saved_map else ""}]))
    return nodes


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg("policy_dir", default_value="", description="exported policy folder; empty = sensors and navigation only"),
        arg("front_scan", default_value="false", description="true for a policy with the front height map (depth camera)"),
        arg("fake", default_value="false"),
        arg("map", default_value="", description="a saved map (yaml): localize with AMCL instead of mapping"),
        arg("save_map", default_value=""),
        arg("places", default_value="", description="a file in rsp_nav/config; empty = Nav2 waits for goals from outside"),
        arg("start", default_value="home", description="the place the robot stands on when the launch starts"),
        arg("visit_list", default_value=""),
        arg("out", default_value="/tmp/robot_nav"),
        OpaqueFunction(function=_setup),
    ])
