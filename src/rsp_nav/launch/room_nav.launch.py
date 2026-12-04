"""Autonomous driving in the simulated room, live (docs/design/nav-plan.md).

  first, in the Isaac container:  ./rospider rl rl/scripts/sim_live.py --ckpt <.pt> [--out ...] [--video ...]
  then:  ros2 launch rsp_nav room_nav.launch.py out:=<prefix> [visit:=true] [real:=true]

  sim_bridge   simulator packets -> scan_raw, imu, joint_states, gait_phase; /cmd_vel -> simulator
  scan_level, leg_odom                            as in rsp_bringup room_slam.launch.py
  nav_stack.launch.py   EKF, slam_toolbox or map_server + AMCL, Nav2: the same file the robot uses
  arm_cam:=true (site, sim_live.py with RSP_ARM_CAM=1; site-plan.md S4): sim_camera (arm camera frames
               over TCP -> depth_cam/...) and rsp_arm's marker node (ArUco -> weld_zone/stand in odom)
  weld:=true (with arm_cam; site-plan.md S6): rsp_arm's arm and seam nodes on the simulated arm
               (rsp/arm/..., joint_states = the simulator's arm angles), tool `tool` m along link5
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
            launch_arguments={"use_sim_time": "true", "map": saved_map, "slam_extra": cfg("slam_extra"), "ns": ns,
                              "ekf_imu_yaw": cfg("ekf_imu_yaw")}.items()),
    ]
    if cfg("arm_cam").lower() == "true":
        nodes += [
            Node(package="rsp_sim_io", executable="sim_camera", name="sim_camera", namespace=ns, output="screen"),
            Node(package="rsp_arm", executable="marker", name="marker", namespace=ns, output="screen",
                 parameters=[{"urdf": os.path.join(DESC, "urdf", "rospider.urdf"), "frame": "odom"}, sim]),
        ]
    if cfg("weld").lower() == "true":
        ARM = get_package_share_directory("rsp_arm")
        files = {"urdf": os.path.join(DESC, "urdf", "rospider.urdf"), "servo_map": os.path.join(DESC, "config", "servos_arm.yaml"),
                 "tool": [float(v) for v in cfg("tool").split(",")]}
        arm_yaml = os.path.join(ARM, "config", "arm.yaml")
        nodes += [
            Node(package="rsp_arm", executable="arm", name="arm", namespace=f"{ns}/arm", output="screen",
                 parameters=[arm_yaml, files, {"lead_s": 0.0}, sim], remappings=[("joint_states", f"/{ns}/arm_joint_states")]),
            Node(package="rsp_arm", executable="seam", name="seam", namespace=f"{ns}/arm", output="screen",
                 parameters=[arm_yaml, files, {"detector": cfg("detector"), "yolo_model": cfg("yolo_model")}, sim],
                 remappings=[("joint_states", f"/{ns}/arm_joint_states"), ("depth", f"/{ns}/depth_cam/depth/image_raw"),
                             ("camera_info", f"/{ns}/depth_cam/depth/camera_info"), ("image", f"/{ns}/depth_cam/rgb/image_raw")],
                 # onnxruntime is not in the ROS image: installed next to the project (site-plan.md S5)
                 additional_env={"PYTHONPATH": "/home/dev/rospider/data/pydeps_ros:" + os.environ.get("PYTHONPATH", "")}),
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
        arg("ekf_imu_yaw", default_value="true", description="the simulator's modelled IMU yaw into the EKF (rsp_odom/config/ekf_imu_yaw.yaml)"),
        arg("arm_cam", default_value="false", description="true: the simulator's arm camera and the ArUco node"),
        arg("weld", default_value="false", description="true: rsp_arm's arm and seam nodes (needs arm_cam)"),
        arg("detector", default_value="depth", description="weld: the seam node's detector, depth | yolo | both"),
        arg("yolo_model", default_value="/home/dev/rospider/data/outputs/weld/yolo/seam_site1/weights/best.onnx"),
        arg("tool", default_value="0.014,0,0.1271", description="weld: the tool tip in end_effector_link's frame [m] (sim_live "
            "RSP_TOOL). Default: the laser tool, its spot 50 mm past the exit (final-plan 8.5); the site's working place "
            "0.36 m before the seam is set for it (a 46 mm rod reaches only to about 0.33 m)"),
        OpaqueFunction(function=_setup),
    ])
