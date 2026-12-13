"""Starts the ROSpider stack of this repository next to the vendor stack.

  ros2 launch rsp_bringup robot.launch.py                       sensor layer only
  ros2 launch rsp_bringup robot.launch.py policy_dir:=<export>  + walking policy (disabled, dry run)
  ros2 launch rsp_bringup robot.launch.py fake:=true ...        with the stand-in instead of a robot

Nothing here moves the robot: the runner starts with enabled false and the servo bridge with
armed false (the `armed` argument, default false). Both have to be changed on purpose.

Arguments: namespace [rsp], params [config/robot.yaml], interfaces [config/interfaces_robot.yaml:
our topic -> vendor topic], urdf, servo_map, policy_dir [empty = no walking nodes],
gait_policy_dir [empty = none: a second runner `runner_gait` with this policy, the tripod prior alone
(config runner_gait, residual_scale 0); it shares joint_targets with `runner`, and only the one that is
enabled publishes], front_scan [true: the policy uses the depth map], fake [false], fake_params.
Our topics live in the namespace: /rsp/imu, /rsp/joint_states, /rsp/scan, /rsp/cmd_vel, ...
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SHARE = get_package_share_directory("rsp_bringup")
DESC = get_package_share_directory("rsp_description")


def _setup(context):
    cfg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    ns, params = cfg("namespace"), cfg("params")
    with open(cfg("interfaces")) as f:
        ext = yaml.safe_load(f)                       # our relative topic -> external topic

    def node(package, executable, name, topics=(), extra=None):
        return Node(package=package, executable=executable, name=name, namespace=ns, output="screen",
                    parameters=[params, extra or {}], remappings=[(t, ext[t]) for t in topics if t in ext])

    nodes = [
        node("rsp_sensors", "imu_adapter", "imu_adapter", ["imu_in"]),
        node("rsp_sensors", "joint_state_adapter", "joint_state_adapter", ["joint_states_in"]),
        node("rsp_sensors", "battery_adapter", "battery_adapter", ["battery_in"]),
        node("rsp_scan_level", "scan_level", "scan_level", ["scan_in"]),
        node("rsp_sensors", "sensor_monitor", "sensor_monitor"),
    ]
    if cfg("policy_dir"):
        paths = {"urdf": cfg("urdf"), "policy_dir": cfg("policy_dir")}
        with open(os.path.join(cfg("policy_dir"), "policy.json")) as f:
            rate = float(yaml.safe_load(f)["policy_rate_hz"])
        nodes += [
            node("rsp_policy_runner", "runner", "runner", extra=paths),
        ]
        if cfg("gait_policy_dir"):
            nodes.append(node("rsp_policy_runner", "runner", "runner_gait",
                              extra={"urdf": cfg("urdf"), "policy_dir": cfg("gait_policy_dir")}))
        nodes += [
            node("rsp_policy_runner", "servo_bridge", "servo_bridge", ["servo_command"],
                 extra={"urdf": cfg("urdf"), "servo_map": cfg("servo_map"), "rate_hz": rate,
                        "armed": cfg("armed").lower() == "true"}),
            node("rsp_odom", "leg_odom", "leg_odom", extra={"urdf": cfg("urdf"), "rate_hz": rate}),
        ]
        if cfg("front_scan").lower() == "true":
            nodes.append(node("rsp_policy_runner", "front_scan", "front_scan", ["depth", "camera_info"],
                              extra={"policy_dir": cfg("policy_dir")}))
    if cfg("fake").lower() == "true":
        with open(cfg("description_urdf")) as f:
            description = f.read()
        # the stand-in publishes under the vendor's names, so the interfaces file is used unchanged
        fake_map = {"imu": "imu_in", "joint_states": "joint_states_in", "battery": "battery_in", "scan": "scan_in",
                    "depth": "depth", "camera_info": "camera_info"}
        nodes += [
            Node(package="rsp_sim_io", executable="fake_robot", name="fake_robot", output="screen",
                 parameters=[cfg("fake_params"), {"urdf": cfg("description_urdf"), "depth_scene": cfg("fake_scene")}],
                 remappings=[(k, ext[v]) for k, v in fake_map.items()] + [("joint_targets", f"/{ns}/joint_targets"),
                                                                          ("rgb", "/depth_cam/rgb/image_raw")]),
            Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
                 parameters=[{"robot_description": description}],
                 remappings=[("joint_states", ext["joint_states_in"])]),
        ]
    return nodes


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg("namespace", default_value="rsp"),
        arg("params", default_value=os.path.join(SHARE, "config", "robot.yaml")),
        arg("interfaces", default_value=os.path.join(SHARE, "config", "interfaces_robot.yaml")),
        arg("urdf", default_value=os.path.join(DESC, "urdf", "rospider_walk.urdf"),
            description="model the policy was trained on: joint limits and leg kinematics"),
        arg("description_urdf", default_value=os.path.join(DESC, "urdf", "rospider.urdf"),
            description="full model with sensor frames, for robot_state_publisher when fake is true"),
        arg("servo_map", default_value=os.path.join(DESC, "config", "servos.yaml")),
        arg("policy_dir", default_value=""),
        arg("gait_policy_dir", default_value="", description="second policy for the tripod prior alone (runner_gait)"),
        arg("armed", default_value="false", description="true: the servo bridge sends to the servos (robot test step)"),
        arg("front_scan", default_value="true"),
        arg("fake", default_value="false"),
        arg("fake_scene", default_value="plane", description="fake:=true: plane (depth_m ahead) or room (control page preview)"),
        arg("fake_params", default_value=os.path.join(SHARE, "config", "fake_robot.yaml")),
        OpaqueFunction(function=_setup),
    ])
