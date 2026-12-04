"""Everything of ours on the robot's board, one switch per part (docs/design/board-plan.md 2).

  ros2 launch rsp_bringup board.launch.py policy_dir:=$HOME/rsp_ws/policy/policy_r1
      sensors + walking policy + command gate + gamepad                     (walk by hand)
  ... nav:=slam                     + EKF, slam_toolbox, Nav2               (walk by hand, map builds)
  ... nav:=map map:=<yaml>          + EKF, map + AMCL, Nav2                 (send goals)
  ... nav:=map map:=<yaml> places:=<file> start:=home visit_list:=a,b       (+ visit named places)
  ... arm:=true [arm_armed:=true]   + arm motion, seam / gap, arm servo bridge

Before: the vendor's autostart is stopped and only its drivers run
(`ros2 launch rsp_bringup vendor_drivers.launch.py`; docs/design/robot-stack.md 3).

Nothing here moves the robot by itself:
  legs  runner `enabled` false and servo_bridge `armed` false (config/robot.yaml); to walk, start
        with legs_armed:=true and then `ros2 param set /rsp/runner enabled true`
  arm   arm_armed:=false (default) = servo_preview only

Parts (all in namespace /rsp):
  robot.launch.py   imu / joint / battery adapters, scan_level, sensor_monitor, runner, servo_bridge, leg_odom
  cmd_gate          (rsp_nav)    teleop beats Nav2; policy limits; timeout; stop
  joy_teleop        (rsp_teleop) teleop:=joy; L1 held = walk. teleop:=none for keyboard in another
                                 terminal: ros2 run rsp_teleop key_teleop --ros-args -r __ns:=/rsp
  nav_stack.launch.py (rsp_nav)  nav:=slam / map
  visit_places      (rsp_nav)    places:=...
  arm.launch.py     (rsp_arm)    arm:=true

The packages of the optional parts are looked up only when the part is switched on, so
rsp_bringup does not depend on rsp_nav (which depends on rsp_bringup).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

BRINGUP = get_package_share_directory("rsp_bringup")


def _setup(context):
    cfg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    on = lambda n: cfg(n).lower() == "true"  # noqa: E731
    ns = "rsp"
    if not cfg("policy_dir"):
        print("[board] no policy_dir: sensors only, the legs cannot walk")
    out = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(BRINGUP, "launch", "robot.launch.py")),
            launch_arguments={"namespace": ns, "policy_dir": cfg("policy_dir"), "front_scan": cfg("front_scan"),
                              "fake": cfg("fake"), "armed": cfg("legs_armed")}.items()),
        Node(package="rsp_nav", executable="cmd_gate", name="cmd_gate", namespace=ns, output="screen"),
    ]
    if cfg("teleop") == "joy":
        teleop = get_package_share_directory("rsp_teleop")
        out.append(Node(package="rsp_teleop", executable="joy_teleop", name="joy_teleop", namespace=ns, output="screen",
                        parameters=[os.path.join(teleop, "config", "teleop.yaml")]))
    nav = cfg("nav")
    if nav in ("slam", "map"):
        NAV = get_package_share_directory("rsp_nav")
        saved_map = cfg("map") if nav == "map" else ""
        if nav == "map" and not saved_map:
            raise RuntimeError("nav:=map needs map:=<saved map yaml>")
        out.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(NAV, "launch", "nav_stack.launch.py")),
            launch_arguments={"map": saved_map, "ns": ns, "cmd_vel": "/cmd_vel"}.items()))
        if cfg("places"):
            out.append(Node(
                package="rsp_nav", executable="visit_places", name="visit_places", namespace=ns, output="screen",
                parameters=[os.path.join(NAV, "config", cfg("places")),
                            {"use_truth": False, "start_place": cfg("start"), "out": cfg("out"), "save_map": "",
                             "visit_list": cfg("visit_list"),
                             "map_origin_file": saved_map.replace(".yaml", "_origin.txt") if saved_map else ""}]))
    elif nav != "none":
        raise RuntimeError(f"nav:={nav}: none, slam or map")
    if on("arm"):
        ARM = get_package_share_directory("rsp_arm")
        out.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ARM, "launch", "arm.launch.py")),
            launch_arguments={"namespace": f"{ns}/arm", "armed": cfg("arm_armed"), "lead_s": cfg("arm_lead_s")}.items()))
    # each included file in a scope of its own: robot.launch.py declares `urdf` (the walking
    # model) and `params`, which otherwise reach arm.launch.py's arguments of the same name
    # (found 2026-12-03: the seam node got the walking URDF without the arm camera's frame)
    return [GroupAction([a], scoped=True) if isinstance(a, IncludeLaunchDescription) else a for a in out]


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg("policy_dir", default_value="", description="exported walking policy (policy.onnx + policy.json)"),
        arg("front_scan", default_value="false", description="false for a blind policy (r1); true feeds the depth map"),
        arg("legs_armed", default_value="false", description="true: the legs' servo bridge sends to the servos"),
        arg("teleop", default_value="joy", description="joy | none"),
        arg("nav", default_value="none", description="none | slam | map"),
        arg("map", default_value=""),
        arg("places", default_value=""),
        arg("start", default_value="home"),
        arg("visit_list", default_value=""),
        arg("out", default_value="/tmp/robot_nav"),
        arg("arm", default_value="false"),
        arg("arm_armed", default_value="false"),
        arg("arm_lead_s", default_value="0.0", description="arm targets sent ahead by this, as the move time (board-plan.md 10)"),
        arg("fake", default_value="false", description="true: the stand-in robot instead of the vendor drivers"),
        OpaqueFunction(function=_setup),
    ])
