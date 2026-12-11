#!/usr/bin/env python3
"""Fillet seam following with the arm, in Isaac (no welding: the tool tip follows the seam).

  ./rospider rl rl/scripts/sim_weld.py [--trials 5] [--name w1] [--video]

Scene: the robot stands with its body fixed in space (legs in the stance, not carrying it: this
script tests the arm and the camera, not standing), a bench in front of it, on the bench a plate
with a second plate standing on it. The seam is the inside corner between the two, across the
front of the robot.

Each trial (the robot is put at a slightly different place and heading in front of the bench):
  1. the arm goes to the view pose (rsp_arm.weld.view_pose, computed for where the seam is
     EXPECTED) and the arm camera's depth image is taken (rsp_arm.seam.add_depth_noise unless
     --no_noise)
  2. rsp_arm.seam.detect_fillet finds the seam in the image; it is put into base_link with the
     camera pose computed from the COMMANDED arm angles and the URDF, as on the robot
  3. rsp_arm.weld.plan_weld plans the pass; an unreachable seam is reported and not run
  4. the plan is sent at --rate Hz, each target rounded to servo ticks (0.24 deg)
  5. rsp_arm.weld.score judges where the tip really was against the TRUE seam

Lines printed: `WELD <i>: ...` per trial and `WELD_END ...`. Saved: data/outputs/weld/<name>.npz
(per-trial traces) and <name>.txt (the table); with --video data/videos/weld_<name>.mp4.

--model_scale s plans with an arm whose links are s times the simulated ones (the real arm's
lengths are not measured; final-plan.md 8). --tool is the rod's length beyond the gripper's
end [m]; the rod is drawn but has no collision shape.
"""
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--trials", type=int, default=5)
parser.add_argument("--name", default="w")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--seam_x", type=float, default=None, help="seam ahead of base_link, nominal [m]")
parser.add_argument("--seam_z", type=float, default=-0.05, help="seam above base_link's origin [m]")
parser.add_argument("--length", type=float, default=0.15, help="seam length [m]")
parser.add_argument("--jitter", default="0.015,0.02,5", help="robot placement: x [m], y [m], yaw [deg], uniform +-")
parser.add_argument("--tool", type=float, default=0.046)
parser.add_argument("--speed", type=float, default=0.010)
parser.add_argument("--rate", type=float, default=20.0)
parser.add_argument("--standoff", type=float, default=0.003)
parser.add_argument("--model_scale", type=float, default=1.0)
parser.add_argument("--no_noise", action="store_true")
parser.add_argument("--kp", type=float, default=100.0)
parser.add_argument("--kd", type=float, default=2.0)
parser.add_argument("--video", action="store_true")
parser.add_argument("--servo", default="", help="path of a seam keypoint model (weld_seam_train.py): during the pass the "
                    "tip is corrected sideways from the arm camera's colour picture")
parser.add_argument("--servo_mode", default="line", choices=["line", "dot"],
                    help="line: the seam's line in the picture against where the plan expects it (the tip's place in the "
                         "picture comes from the arm model). dot: the laser's spot is found in the picture and put on the "
                         "line (no arm model; needs --laser)")
parser.add_argument("--detect", default="depth", choices=["depth", "yolo", "nominal"],
                    help="how the seam is found before the pass. depth: two planes in the depth image. yolo: the keypoint "
                         "model's line in the colour picture, put on the plane at the EXPECTED seam height (no depth). "
                         "nominal: no look at all, the seam where it is expected")
parser.add_argument("--laser", action="store_true", help="the laser holder of hardware/laser_tool instead of the rod: the tip "
                    "is the laser's spot --laser_dist ahead of the pointer, 14 mm beside the tool axis; the spot is on the seam")
parser.add_argument("--laser_dist", type=float, default=0.05)
parser.add_argument("--model", default="rospider", help="URDF/USD name. rospider_laser_v14 (12/05): the printed laser end "
                    "effector assembled on the URDF (src/rsp_description/scripts/add_laser_tool.py): its meshes, 110 g and "
                    "collision shapes instead of the gripper; the pointer on the tool axis; implies --laser")
parser.add_argument("--arrive", default="", help="dx,dy [m],dyaw [deg]: where the robot stands off its nominal place when it "
                    "arrives (from a navigation run). It then looks, works out how far off it stands and is put right "
                    "(--dock_noise), before the trials' own small offsets")
parser.add_argument("--dock_noise", default="0.005,1.0", help="how well the body is put right after the first look: m, deg (sd)")
parser.add_argument("--freeze_j2", type=float, default=None, help="hold joint2 at this angle [rad] (12/10: the broken "
                    "joint2 servo replaced by the rigid mock-up hardware/arm_servo_mock): the plan, the view pose and every "
                    "correction use joint1, joint3 and joint4 only (rsp_arm Arm.freeze); the simulated joint2 is held there")
parser.add_argument("--look_back", type=float, default=0.0, help="[m] (12/10, joint2 held): the first look is taken "
                    "standing this much further back (the camera needs 0.31 m to the seam and, with joint2 held in the "
                    "weld pose, cannot draw back); then the robot steps forward by it, off by --dock_noise, and the seam it "
                    "saw is moved by the step it MEANT to take")
parser.add_argument("--servo_hz", type=float, default=5.0)
parser.add_argument("--servo_gain", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
TOOL_MODEL = args.model.startswith("rospider_laser")
if TOOL_MODEL:
    args.laser = True
if args.seam_x is None:
    args.seam_x = 0.36 if args.laser else 0.33      # where the tool reaches at 45 deg and the camera still sees (final-plan 8.2, 8.5)
if args.laser:
    args.standoff = 0.0                             # the spot itself goes on the seam
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/rsp_arm"))
from rsp_arm.kinematics import ARM_JOINTS, Arm  # noqa: E402
from rsp_arm.seam import Seam, SeamParams, add_depth_noise, depth_to_points, detect_fillet  # noqa: E402
from rsp_arm.seam_image import fit_line, project, side_correction  # noqa: E402
from rsp_arm.weld import PASS, WeldParams, plan_weld, score, view_pose  # noqa: E402

yolo = None
MODEL = args.servo or ("data/outputs/weld/yolo/seam1/weights/best.pt" if args.detect == "yolo" else "")
servo_on = bool(args.servo)
if MODEL:
    sys.path.insert(0, str(REPO / "data/pydeps"))
    from ultralytics import YOLO
    yolo = YOLO(MODEL if os.path.isabs(MODEL) else str(REPO / MODEL))

URDF = REPO / "src/rsp_description/urdf" / f"{args.model}.urdf"
USD = REPO / "data/usd" / f"{args.model}.usd"
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
TICK = math.radians(0.24)
W, H, HFOV = 640, 400, 1.288            # Aurora 930 colour-aligned depth, 73.8 deg across (sensors.md 6)
BASE_Z = 0.11609                        # base_link above base_footprint (URDF base_joint)
PLATE_T, WALL_T, WALL_H, PLATE_D = 0.006, 0.006, 0.06, 0.12

rng = np.random.default_rng(args.seed)
dev = "cuda:0"
PHYS_DT = 0.005
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYS_DT, device=dev))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=1500.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=1500.0))

# ---- workpiece, fixed in the world. Seam: x = SX, z = SZ, y in [-L/2, L/2]; the wall is beyond it.
SX, SZ, L = args.seam_x, BASE_Z + args.seam_z, args.length


def box(path, size, pos, colour):
    cfg = sim_utils.CuboidCfg(size=size, collision_props=sim_utils.CollisionPropertiesCfg(),
                              visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour, roughness=0.8))
    cfg.func(path, cfg, translation=pos)


bench_h = SZ - PLATE_T
box("/World/bench", (0.30, 0.50, bench_h), (SX + 0.03, 0.0, bench_h / 2), (0.25, 0.22, 0.20))
box("/World/plate", (PLATE_D, L, PLATE_T), (SX - PLATE_D / 2 + WALL_T, 0.0, SZ - PLATE_T / 2), (0.55, 0.56, 0.58))
box("/World/wall", (WALL_T, L, WALL_H), (SX + WALL_T / 2, 0.0, SZ + WALL_H / 2), (0.50, 0.52, 0.55))
N1, N2 = np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])
SEAM_W = Seam(np.array([SX, L / 2, SZ]), np.array([SX, -L / 2, SZ]), np.array([0.0, -1.0, 0.0]), (N1, N2),
              (N1 + N2) / math.sqrt(2), 90.0, 0.0, 0)

# ---- robot
EFFORT = {"joint1": 1.96, "joint2": 3.43}
# the mock-up is rigid: a held joint2 gets a stiff, strong drive instead of the servo's (no sag under the arm's weight)
KP2, KD2 = (1e5, 1e3) if args.freeze_j2 is not None else (args.kp, args.kd)
if args.freeze_j2 is not None:
    EFFORT["joint2"] = 1e4
robot = Articulation(ArticulationCfg(
    prim_path="/World/robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD), activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0,
                                                     disable_gravity=bool(os.environ.get("RSP_WELD_NOGRAV"))),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True, enabled_self_collisions=False, solver_position_iteration_count=16,
            solver_velocity_iteration_count=2)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos=dict(HW["stance"])),
    actuators={
        "legs": ImplicitActuatorCfg(joint_names_expr=["coxa_.*", "femur_.*", "tibla_.*"], effort_limit_sim=2.45,
                                    velocity_limit_sim=5.82, stiffness=100.0, damping=2.0, armature=0.01),
        "arm_big": ImplicitActuatorCfg(joint_names_expr=["joint1", "joint2"], effort_limit_sim=EFFORT,
                                       velocity_limit_sim=5.82, stiffness={"joint1": args.kp, "joint2": KP2},
                                       damping={"joint1": args.kd, "joint2": KD2}, armature=0.01),
        "arm_small": ImplicitActuatorCfg(joint_names_expr=["joint3", "joint4", "joint5"], effort_limit_sim=1.18,
                                         velocity_limit_sim=5.24, stiffness=args.kp, damping=args.kd, armature=0.005),
        "gripper": ImplicitActuatorCfg(joint_names_expr=["r_joint"] if TOOL_MODEL else ["r_joint", "l_.*", "r_.*_joint"], effort_limit_sim=1.18,
                                       velocity_limit_sim=5.24, stiffness=20.0, damping=0.5, armature=0.002),
    }))


def rot_to_quat(R) -> tuple:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))
    x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    return ((R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x))


def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


# the arm camera: the optical frame is the URDF's depth_cam_frame = depth_cam_link turned by
# depth_cam_joint_sim (rpy -90, 0, -90 deg); x right, y down, z forward
FOCAL = 10.0
arm_cam = Camera(CameraCfg(
    prim_path="/World/robot/depth_cam_link/weld_cam", update_period=0.0, height=H, width=W,
    data_types=["distance_to_image_plane", "rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=2 * FOCAL * math.tan(HFOV / 2),
                                     clipping_range=(0.02, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=rot_to_quat(rpy(-math.pi / 2, 0.0, -math.pi / 2)),
                               convention="ros")))
view_cam = None
if args.video:
    view_cam = Camera(CameraCfg(
        prim_path="/World/view_cam", update_period=0.0, height=540, width=960, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world")))

sim.reset()
if view_cam is not None:
    eye = torch.tensor([[SX - 0.22, -0.42, SZ + 0.26]], device=dev)
    view_cam.set_world_poses_from_view(eye, torch.tensor([[SX - 0.02, 0.0, SZ + 0.02]], device=dev))

names = robot.joint_names
arm_ids = [names.index(n) for n in ARM_JOINTS]
base_id = robot.find_bodies("base_link")[0][0]
link5_id = robot.find_bodies("link5")[0][0]
cam_link_id = robot.find_bodies("depth_cam_link")[0][0]
# hardware/laser_tool/dimensions.json, in link5: the pointer's axis 14 mm toward +x, its exit 157.1 mm out
LASER_X, LASER_EXIT, LASER_TAIL = 0.014, 0.1571, 0.0671
if TOOL_MODEL:                          # from the URDF: gripper_joint (link5 -> gripper_link) + laser_exit_joint
    import xml.etree.ElementTree as ET
    _j = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
    _g = np.array([float(v) for v in _j["gripper_joint"].find("origin").get("xyz").split()])
    _e = np.array([float(v) for v in _j["laser_exit_joint"].find("origin").get("xyz").split()])
    assert np.allclose(_e[:2], 0) and abs(_g[1]) < 1e-9, "the pointer is expected on gripper_link's z axis"
    LASER_X, LASER_EXIT = float(_g[0]), float(_g[2] + _e[2])
TOOL = (LASER_X, 0.0, LASER_EXIT - 0.08 + args.laser_dist) if args.laser else args.tool
arm_true = Arm(URDF, tool=TOOL)                             # the simulated arm
arm = Arm(URDF, tool=TOOL, length_scale=args.model_scale)   # the model the commands come from
cam_model = Arm(URDF, tip="depth_cam_frame", length_scale=args.model_scale)
if args.freeze_j2 is not None:
    arm.freeze(1, args.freeze_j2)
    cam_model.freeze(1, args.freeze_j2)
TIP_OFF = arm_true.steps[-2][1] + (arm_true.steps[-1][1] if np.any(np.asarray(TOOL) != 0) else 0.0)   # link5 -> tip, in link5
if args.laser and not TOOL_MODEL:
    dark = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.03, 0.03))
    shoe = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.82))
    c = sim_utils.CylinderCfg(radius=0.0065, height=LASER_EXIT - LASER_TAIL, axis="Z", visual_material=dark)
    c.func("/World/robot/link5/laser", c, translation=(LASER_X, 0.0, (LASER_EXIT + LASER_TAIL) / 2))
    c = sim_utils.CylinderCfg(radius=0.0094, height=0.0471, axis="Z", visual_material=shoe)       # the holder's tube
    c.func("/World/robot/link5/laser_tube", c, translation=(LASER_X, 0.0, 0.0655 + 0.0471 / 2))
    for side in (-1.0, 1.0):                                                                       # the two shoes, as boxes
        c = sim_utils.CuboidCfg(size=(0.0129, 0.0154, 0.0181), visual_material=shoe)
        c.func(f"/World/robot/link5/shoe_{'l' if side > 0 else 'r'}", c, translation=(-0.0015, side * 0.01245, 0.0945 + 0.0181 / 2))
    c = sim_utils.CuboidCfg(size=(0.0115, 0.0098, 0.0181), visual_material=shoe)                    # the left shoe's column
    c.func("/World/robot/link5/shoe_col", c, translation=(0.0107, 0.0152, 0.0945 + 0.0181 / 2))
if args.laser:
    spot_cfg = sim_utils.SphereCfg(radius=0.002, visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.01, 1.0, 0.05), emissive_color=(0.05, 6.0, 0.3)))
    spot_cfg.func("/World/laser_spot", spot_cfg, translation=(0.0, 0.0, -1.0))
elif args.tool:
    rod = sim_utils.CylinderCfg(radius=0.002, height=args.tool, axis="Z",
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.5, 0.1)))
    rod.func("/World/robot/link5/rod", rod, translation=(0.0, 0.0, 0.08 + args.tool / 2))

XL = args.seam_x + args.look_back                 # where the seam is expected from where the robot looks
view = view_pose(cam_model, np.array([XL, 0.0, args.seam_z]))
if view is None:
    print("WELD_END no view pose: the camera cannot get 0.31 m away from the expected seam", flush=True)
    os._exit(1)
Q_VIEW = np.array([*view[0], 0.0])
print(f"WELD view pose {np.round(Q_VIEW, 3).tolist()} rad: axis misses the expected seam centre by "
      f"{view[1] * 1000:.0f} mm, from {view[2]:.2f} m", flush=True)

target = robot.data.default_joint_pos.clone()
sub = max(1, int(round(1.0 / (args.rate * PHYS_DT))))
writer = None
K = (W / 2 / math.tan(HFOV / 2), W / 2 / math.tan(HFOV / 2), (W - 1) / 2, (H - 1) / 2)


def pose(body_id) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(robot.data.body_quat_w[0, body_id].tolist())
    T[:3, 3] = robot.data.body_pos_w[0, body_id].cpu().numpy()
    return T


def command(q_arm, steps: int, record=None, phase=0):
    """Hold the arm target `q_arm` (rounded to ticks) for `steps` physics steps."""
    global writer
    q = np.round(np.asarray(q_arm, float) / TICK) * TICK
    target[0, arm_ids] = torch.tensor(q, dtype=torch.float32, device=dev)
    for _ in range(steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(PHYS_DT)
    if record is not None:
        Tb, T5 = pose(base_id), pose(link5_id)
        tip_w = T5[:3, 3] + T5[:3, :3] @ TIP_OFF
        record["tip"].append(np.linalg.inv(Tb)[:3, :3] @ (tip_w - Tb[:3, 3]))
        record["axis"].append(Tb[:3, :3].T @ T5[:3, 2])
        record["q"].append(robot.data.joint_pos[0, arm_ids].cpu().numpy())
        record["cmd"].append(q)
        record["phase"].append(phase)
        if "clear" in record:
            record["clear"].append(tool_clearance())
        if "spot" in record:
            sp = laser_spot() if args.laser else None
            record["spot"].append(np.full(3, np.nan) if sp is None else np.linalg.inv(Tb)[:3, :3] @ (sp - Tb[:3, 3]))
    if view_cam is not None and record is not None and len(record["tip"]) % 2 == 0:
        if args.laser:
            show_spot(laser_spot() if phase in (1, 2) else None)
        sim.render()
        view_cam.update(PHYS_DT * steps)
        frame = view_cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        if writer is None:
            import imageio_ffmpeg
            out = REPO / "data/videos" / f"weld_{args.name}.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", "960x540", "-r", str(int(args.rate / 2)), "-i", "-", "-pix_fmt", "yuv420p", str(out)],
                stdin=subprocess.PIPE)
        writer.stdin.write(frame.tobytes())


def move(q_from, q_to, secs: float, record=None):
    n = max(2, int(secs * args.rate))
    for s in np.linspace(0.0, 1.0, n):
        s = 10 * s**3 - 15 * s**4 + 6 * s**5
        command(q_from + s * (np.asarray(q_to) - q_from), sub, record)


# ---- helpers of the trials
import cv2  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

stage = omni.usd.get_context().get_stage()
OUT = REPO / "data/outputs/weld"
OUT.mkdir(parents=True, exist_ok=True)
R_OPT = rpy(-math.pi / 2, 0.0, -math.pi / 2)
if TOOL_MODEL:                                    # the jaw at ON (r_joint 0.25 = pulse 560): the laser is on
    robot.data.default_joint_pos[0, names.index("r_joint")] = 0.25
    target[:] = robot.data.default_joint_pos
elif args.laser:                                  # the gripper closed onto the pointer: the laser is on
    on = {"r_joint": -0.43, "l_joint": 0.43, "l_in_joint": 0.43, "l_out_joint": 0.43, "r_in_joint": 0.43, "r_out_joint": -0.43}
    for n, v in on.items():
        robot.data.default_joint_pos[0, names.index(n)] = v
    target[:] = robot.data.default_joint_pos


def _tool_points():
    """Points on the tool's surface in its link frames (gripper_link, r_link), from the URDF visuals: STL vertices
    and the pointer cylinder's outline. For the clearance between the tool and the workpiece."""
    import struct
    import xml.etree.ElementTree as ET
    out = {}
    for link in ET.parse(URDF).getroot().findall("link"):
        if link.get("name") not in ("gripper_link", "r_link"):
            continue
        pts = []
        for vis in link.findall("visual"):
            o = np.array([float(v) for v in vis.find("origin").get("xyz").split()])
            m, c = vis.find("geometry/mesh"), vis.find("geometry/cylinder")
            if m is not None:
                fn = m.get("filename").replace("package://rsp_description/", str(REPO / "src/rsp_description") + "/")
                b = Path(fn).read_bytes()
                n = struct.unpack("<I", b[80:84])[0]
                v = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"]
                v = np.unique(np.round(v.reshape(-1, 3).astype(float), 2), axis=0)
                pts.append(v * float(m.get("scale", "1 1 1").split()[0]) + o)
            elif c is not None:
                r_, l_ = float(c.get("radius")), float(c.get("length"))
                a_ = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                for z_ in np.linspace(-l_ / 2, l_ / 2, 10):
                    pts.append(np.stack([r_ * np.cos(a_), r_ * np.sin(a_), np.full_like(a_, z_)], 1) + o)
        out[link.get("name")] = np.concatenate(pts)
    return out


TOOL_PTS = _tool_points() if TOOL_MODEL else {}
TOOL_BODY_IDS = {n: robot.find_bodies(n)[0][0] for n in TOOL_PTS}
WORK_BOXES = {"bench": ((SX + 0.03, 0.0, bench_h / 2), (0.30, 0.50, bench_h)),
              "plate": ((SX - PLATE_D / 2 + WALL_T, 0.0, SZ - PLATE_T / 2), (PLATE_D, L, PLATE_T)),
              "wall": ((SX + WALL_T / 2, 0.0, SZ + WALL_H / 2), (WALL_T, L, WALL_H))}


def tool_clearance():
    """Least distance [m] from the tool's surface points to the bench, plate and wall (< 0: inside), and which."""
    best = (np.inf, "")
    for n, P in TOOL_PTS.items():
        T = pose(TOOL_BODY_IDS[n])
        W_ = P @ T[:3, :3].T + T[:3, 3]
        for name, (c, size) in WORK_BOXES.items():
            q_ = np.abs(W_ - np.array(c)) - np.array(size) / 2
            d_ = np.linalg.norm(np.maximum(q_, 0), axis=1) + np.minimum(q_.max(1), 0)
            if d_.min() < best[0]:
                best = (float(d_.min()), name)
    return best


def laser_spot():
    """Where the beam meets the workpiece or the bench (world), or None."""
    T5 = pose(link5_id)
    o, d = T5[:3, 3] + T5[:3, :3] @ np.array([LASER_X, 0.0, LASER_EXIT]), T5[:3, 2]
    best = None
    faces = [(2, SZ, (SX - PLATE_D + WALL_T, SX), (-L / 2, L / 2)),            # plate top: z = SZ, x and y ranges
             (0, SX, (SZ, SZ + WALL_H), (-L / 2, L / 2)),                      # wall face: x = SX, z and y ranges
             (2, bench_h, (SX - 0.12, SX + 0.18), (-0.25, 0.25))]              # bench top
    for axis, value, r1, r2 in faces:
        if abs(d[axis]) < 1e-9:
            continue
        k = (value - o[axis]) / d[axis]
        if k <= 0 or (best is not None and k >= best[0]):
            continue
        p = o + k * d
        u1, u2 = (p[0], p[1]) if axis == 2 else (p[2], p[1])
        if r1[0] <= u1 <= r1[1] and r2[0] <= u2 <= r2[1]:
            best = (k, p)
    return None if best is None else best[1]


def show_spot(p):
    ops = {op.GetOpName(): op for op in UsdGeom.Xformable(stage.GetPrimAtPath("/World/laser_spot")).GetOrderedXformOps()}
    ops["xformOp:translate"].Set(Gf.Vec3d(*([0.0, 0.0, -1.0] if p is None else [float(v) for v in p])))


def picture():
    """The arm camera's colour picture (BGR) and depth [m], now."""
    if args.laser:
        show_spot(laser_spot())
    sim.render()
    arm_cam.update(PHYS_DT, force_recompute=True)
    bgr = np.ascontiguousarray(arm_cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)[..., ::-1])
    depth = arm_cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy().astype(float)
    depth[~np.isfinite(depth)] = 0.0
    return bgr, depth


def cam_true() -> np.ndarray:
    T = pose(cam_link_id)
    T[:3, :3] = T[:3, :3] @ R_OPT
    return T


def find_spot(bgr):
    """The laser's spot in the picture: the centre of the strongest green blob, or None
    (green excess G - max(R, B), as the user's irc2026 LaserProgress does)."""
    g = bgr[..., 1].astype(int) - np.maximum(bgr[..., 0], bgr[..., 2]).astype(int)
    m = g > 60
    if m.sum() < 4:
        return None
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return cen[k] if st[k, cv2.CC_STAT_AREA] >= 4 else None


def set_robot(x, y, yaw):
    root = robot.data.default_root_state.clone()
    root[0, 0], root[0, 1] = x, y
    root[0, 3:7] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], device=dev)
    robot.write_root_pose_to_sim(root[:, :7])
    robot.write_root_velocity_to_sim(root[:, 7:])
    jp = robot.data.default_joint_pos.clone()
    jp[0, arm_ids] = torch.tensor(Q_VIEW, dtype=torch.float32, device=dev)
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    target[:] = jp
    command(Q_VIEW, int(1.0 / PHYS_DT))                       # settle in the view pose


NOMINAL = Seam(np.array([XL, L / 2, args.seam_z]), np.array([XL, -L / 2, args.seam_z]), np.array([0.0, -1.0, 0.0]),
               (N1, N2), (N1 + N2) / math.sqrt(2), 90.0, 0.0, 0)


def look(seed_):
    """One look from the view pose with the chosen method. Returns (seam in base_link or None, note)."""
    bgr, depth = picture()
    pc, Rc = cam_model.fk(np.round(Q_VIEW / TICK) * TICK)   # the camera where the arm MODEL has it
    T_model = np.eye(4)
    T_model[:3, :3], T_model[:3, 3] = Rc, pc
    if args.detect == "nominal":
        return NOMINAL, "no look", bgr, depth
    if args.detect == "depth":
        d = np.where(depth >= 0.30, depth, 0.0) if args.no_noise else add_depth_noise(depth, rng)   # nothing nearer than 0.3 m either way
        why = []
        # Which inside corner is the work: the one at the height the work is known to be at (the
        # robot's own place and heading may be off by centimetres and degrees, the height is not),
        # lying flat, within 0.2 m of where its middle is expected. The bench standing on the floor
        # makes another inside corner 66 mm lower.
        want = Rc.T @ (np.array([XL, 0.0, args.seam_z]) - pc)

        def at_work_height(p0_c, v_c):
            p_b, v_b = pc + Rc @ p0_c, Rc @ v_c
            return abs(p_b[2] - args.seam_z) < 0.025 and abs(v_b[2]) < 0.2

        s_cam = detect_fillet(depth_to_points(d, K), SeamParams(seed=seed_), why=why, expected=(want, 0.20), accept=at_work_height)
        if s_cam is None:
            return None, f"{why[0] if why else '?'}; depth valid {np.mean(d > 0) * 100:.0f} %", bgr, depth
        return s_cam.moved(T_model), "", bgr, depth
    res = yolo.predict(bgr, verbose=False, conf=0.5)[0]       # "yolo": the line in the picture on the expected plane
    if not len(res.boxes):
        return None, "the keypoint model sees no seam", bgr, depth
    kp = res.keypoints.xy[int(res.boxes.conf.argmax())].cpu().numpy()
    p0, n = fit_line(kp)
    t = np.array([n[1], -n[0]])
    ends = []
    for uv in (p0 + ((kp[0] - p0) @ t) * t, p0 + ((kp[-1] - p0) @ t) * t):   # the two outer points, on the fitted line
        ray = Rc @ np.array([(uv[0] - K[2]) / K[0], (uv[1] - K[3]) / K[1], 1.0])
        if abs(ray[2]) < 1e-6:
            return None, "the seam is seen edge-on", bgr, depth
        k = (args.seam_z - pc[2]) / ray[2]
        ends.append(pc + k * ray)
    a_, b_ = ends
    dvec = (b_ - a_) / np.linalg.norm(b_ - a_)
    n2 = np.cross(dvec, N1)
    n2 = n2 if n2[0] < 0 else -n2                               # the wall's face looks back at the robot
    return Seam(a_, b_, dvec, (N1, n2), (N1 + n2) / np.linalg.norm(N1 + n2), 90.0, 0.0, 0), "", bgr, depth


jx, jy, jyaw = (float(v) for v in args.jitter.split(","))
arrive = [float(v) for v in args.arrive.split(",")] if args.arrive else None
dock_m, dock_deg = (float(v) for v in args.dock_noise.split(","))
rows, traces, n_spot_seen, n_spot_checks = [], {}, 0, 0
for trial in range(args.trials):
    dx, dy, dyaw = 0.0, 0.0, 0.0                              # the first trial is the nominal place
    if trial:
        dx, dy, dyaw = rng.uniform(-jx, jx), rng.uniform(-jy, jy), math.radians(rng.uniform(-jyaw, jyaw))
    tag = f"WELD {trial + 1}: "
    if arrive is not None:
        # arrival from the walk: stand where the walk left the robot, look, and be put right
        ax_, ay_, ayaw_ = arrive[0] + dx, arrive[1] + dy, math.radians(arrive[2]) + dyaw
        set_robot(ax_, ay_, ayaw_)
        seam0, note, _, _ = look(args.seed + 1000 + trial)
        tag += f"arrived {ax_ * 1000:+.0f} mm, {ay_ * 1000:+.0f} mm, {math.degrees(ayaw_):+.1f} deg off; "
        if seam0 is None:
            rows.append(tag + f"NO SEAM at arrival ({note})")
            print(rows[-1], flush=True)
            continue
        d0 = seam0.direction if seam0.direction[1] < 0 else -seam0.direction
        th = math.atan2(d0[1], d0[0]) + math.pi / 2             # turn that makes the seam run along -y
        mid = (seam0.a + seam0.b) / 2
        m0 = np.array([args.seam_x, 0.0])
        c, s_ = math.cos(th), math.sin(th)
        tx, ty = mid[:2] - np.array([[c, -s_], [s_, c]]) @ m0   # step that puts the seam's middle at its nominal place
        tx, ty, th = tx + rng.normal(0, dock_m), ty + rng.normal(0, dock_m), th + math.radians(rng.normal(0, dock_deg))
        ca, sa = math.cos(ayaw_), math.sin(ayaw_)
        dx, dy, dyaw = ax_ + ca * tx - sa * ty, ay_ + sa * tx + ca * ty, ayaw_ + th
        tag += f"step {math.hypot(tx, ty) * 1000:.0f} mm and {math.degrees(th):+.1f} deg, then "
    lb = args.look_back
    set_robot(dx - lb * math.cos(dyaw), dy - lb * math.sin(dyaw), dyaw)
    tag += f"robot at {dx * 1000:+.0f} mm, {dy * 1000:+.0f} mm, {math.degrees(dyaw):+.1f} deg; "
    rec = {k: [] for k in ("tip", "axis", "q", "cmd", "phase", "spot") + (("clear",) if TOOL_MODEL else ())}

    # 1-2: look, detect
    seam, note, bgr, depth = look(args.seed + trial)
    if lb > 0.0:
        # step forward by lb: the robot lands off by the dock noise; the seam it saw is moved by the step it meant
        ex, ey, eyaw = rng.normal(0, dock_m), rng.normal(0, dock_m), math.radians(rng.normal(0, dock_deg))
        set_robot(dx + ex, dy + ey, dyaw + eyaw)
        tag += f"looked from {lb * 1000:.0f} mm back, stepped in off by {ex * 1000:+.1f} / {ey * 1000:+.1f} mm, {math.degrees(eyaw):+.1f} deg; "
        if seam is not None:
            T_step = np.eye(4)
            T_step[0, 3] = -lb
            seam = seam.moved(T_step)
    Tb = pose(base_id)
    Tbw = np.linalg.inv(Tb)
    seam_true = SEAM_W.moved(Tbw)                             # the true seam in base_link
    if trial == 0:                                            # what the arm camera saw, for a look
        dimg = np.clip(depth / 0.8 * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(str(OUT / f"{args.name}_view.png"), np.hstack([bgr, cv2.cvtColor(dimg, cv2.COLOR_GRAY2BGR)]))
        np.save(OUT / f"{args.name}_depth.npy", depth.astype(np.float32))
    if seam is None:
        rows.append(tag + f"NO SEAM ({note})")
        print(rows[-1], flush=True)
        continue
    v = seam_true.direction
    d_line = [np.linalg.norm((p - seam_true.a) - ((p - seam_true.a) @ v) * v) for p in (seam.a, seam.b)]
    ends = sorted([float((seam.a - seam_true.a) @ v), float((seam.b - seam_true.a) @ v)])
    det = (f"seam ({args.detect}) {max(d_line) * 1000:.1f} mm off the true line, "
           f"{math.degrees(math.acos(min(1.0, abs(seam.direction @ v)))):.1f} deg, ends {ends[0] * 1000:+.0f} / "
           f"{(ends[1] - seam_true.length) * 1000:+.0f} mm; ")

    # 3: plan
    plan = plan_weld(arm, seam, WeldParams(speed=args.speed, rate=args.rate, standoff=args.standoff), q_start=Q_VIEW)
    if not plan.ok:
        rows.append(tag + det + "NOT RUN: " + plan.reason)
        print(rows[-1], flush=True)
        continue

    # 4: run
    n_pass, k_pass = int((plan.phase == PASS).sum()), 0
    corr, q_prev, n_fix, n_lost = np.zeros(3), None, 0, 0     # sideways correction of the tip, base_link [m]
    every = max(1, int(round(args.rate / args.servo_hz)))
    for q, ph in zip(plan.Q, plan.phase):
        if ph == PASS and k_pass % every == 0 and (servo_on or args.laser):
            img, _ = picture()
            pc_n, Rc_n = cam_model.fk(q)                       # the camera where the PLAN has it
            tip_c = Rc_n.T @ (arm.fk(q)[0] - pc_n)
            if args.laser:                                     # is the spot in the camera's view, or behind the tool?
                Tc = cam_true()
                sp = laser_spot()
                n_spot_checks += 1
                if sp is not None:
                    uv = project(K, Tc[:3, :3].T @ (sp - Tc[:3, 3]))[0]
                    seen = find_spot(img)
                    n_spot_seen += bool(seen is not None and np.linalg.norm(seen - uv) < 8.0)
            if servo_on:
                res = yolo.predict(img, verbose=False, conf=0.5)[0]
                ends_c = np.array([Rc_n.T @ (p - pc_n) for p in (seam.a, seam.b)])
                spot_px = find_spot(img) if args.servo_mode == "dot" else None
                if len(res.boxes) and ends_c[:, 2].min() > 0.02 and (args.servo_mode == "line" or spot_px is not None):
                    line = fit_line(res.keypoints.xy[int(res.boxes.conf.argmax())].cpu().numpy())
                    if args.servo_mode == "dot":               # the spot that is SEEN onto the line that is SEEN
                        shift = Rc_n @ np.array([line[1][0], line[1][1], 0.0]) * (-float((spot_px - line[0]) @ line[1]) * tip_c[2] / K[0])
                    else:
                        shift = side_correction(line, fit_line(project(K, ends_c)), project(K, tip_c)[0], tip_c[2], K[0], Rc_n)
                    corr = corr + args.servo_gain * shift
                    n_fix += 1
                else:
                    n_lost += 1
            if trial == 0 and k_pass == (n_pass // 2 // every) * every:
                Tc = cam_true()
                mark = img.copy()
                for pw in np.linspace(SEAM_W.a, SEAM_W.b, 40):
                    pc_ = Tc[:3, :3].T @ (pw - Tc[:3, 3])
                    if pc_[2] > 0.02:
                        cv2.circle(mark, tuple(int(v_) for v_ in project(K, pc_)[0]), 2, (0, 200, 255), -1)
                cv2.imwrite(str(OUT / f"{args.name}_pass.png"), np.hstack([img, mark]))
        if ph == PASS and servo_on:
            # the same tip target, moved by the correction, solved from the previous angles
            q_new, ok = arm.ik(arm.fk(q)[0] + corr, plan.pitch, q if q_prev is None else q_prev)
            q = q_new if ok else q
            q_prev = q
        command(q, sub, rec, int(ph))
        k_pass += int(ph == PASS)
    move(plan.Q[-1], Q_VIEW, 2.0, None)

    # 5: judge
    ph = np.array(rec["phase"])
    m = ph == PASS
    t = np.arange(len(ph)) / args.rate
    s = score(seam_true, np.array(rec["tip"])[m], np.array(rec["axis"])[m], t[m], args.standoff)
    line_ = (f"pass: side RMS {s['side_rms_mm']:.2f} mm (mean {s['side_mean_mm']:+.2f}, max {s['side_max_mm']:.2f}), out of the corner "
             f"{s['off_mean_mm'] + args.standoff * 1000:.2f} mm (wanted {args.standoff * 1000:.1f}), covered {s['cover_pct']:.0f} %, "
             f"speed {s['speed_mean_mm_s']:.1f} mm/s, tool pitch {math.degrees(plan.pitch):.0f} deg (wanted "
             f"{math.degrees(plan.pitch_wanted):.0f}), travel angle up to {s['travel_max_deg']:.0f} deg{', reversed' if plan.reversed else ''}")
    if args.laser:
        sp = np.array(rec["spot"])[m]
        ok_ = np.isfinite(sp[:, 0])
        rel = sp[ok_] - seam_true.a
        dist = np.linalg.norm(rel - np.outer(rel @ v, v), axis=1)
        al = rel @ v
        bins = np.zeros(max(1, int(round(seam_true.length / 0.0005))), bool)
        near = dist < 0.002
        for i in np.flatnonzero(near[:-1] & near[1:]):
            lo_, hi_ = sorted((al[i], al[i + 1]))
            bins[max(0, int(lo_ / 0.0005)):min(len(bins), int(hi_ / 0.0005) + 1)] = True
        s["spot_rms_mm"], s["spot_max_mm"], s["spot_cover_pct"] = float(np.sqrt(np.mean(dist**2)) * 1000), float(dist.max() * 1000), float(bins.mean() * 100)
        line_ += (f"; LASER SPOT {s['spot_rms_mm']:.2f} mm RMS from the seam (max {s['spot_max_mm']:.2f}), within 2 mm over "
                  f"{s['spot_cover_pct']:.0f} % of the seam, on the work {ok_.mean() * 100:.0f} % of the time")
    if TOOL_MODEL:
        cl = rec["clear"]
        cp = [c for c, p_ in zip(cl, rec["phase"]) if p_ == PASS]
        s["clear_pass_mm"], s["clear_all_mm"] = min(c[0] for c in cp) * 1000, min(c[0] for c in cl) * 1000
        line_ += (f"; TOOL to the work: least {s['clear_pass_mm']:.1f} mm in the pass ({min(cp)[1]}), "
                  f"{s['clear_all_mm']:.1f} mm over the run ({min(cl)[1]})")
    if servo_on:
        line_ += f"; picture correction ({args.servo_mode}) {n_fix} looks ({n_lost} unusable), last {np.linalg.norm(corr) * 1000:.2f} mm"
    rows.append(tag + det + line_)
    print(rows[-1], flush=True)
    traces[f"t{trial + 1}"] = {**{k: np.array([c[0] for c in v] if k == "clear" else v) for k, v in rec.items()}, "seam_true": np.stack([seam_true.a, seam_true.b]),
                               "seam_found": np.stack([seam.a, seam.b]), "score": s}

if writer is not None:
    writer.stdin.close()
    writer.wait()
out = REPO / "data/outputs/weld"
out.mkdir(parents=True, exist_ok=True)
(out / f"{args.name}.txt").write_text("\n".join(rows) + "\n")
np.savez_compressed(out / f"{args.name}.npz", **{f"{k}_{kk}": vv for k, tr in traces.items() for kk, vv in tr.items() if kk != "score"})
ok = [tr["score"] for tr in traces.values()]
if ok:
    print(f"WELD_END {len(ok)}/{args.trials} passes run; side RMS median {np.median([s['side_rms_mm'] for s in ok]):.2f} mm, "
          f"worst {max(s['side_rms_mm'] for s in ok):.2f} mm; covered median {np.median([s['cover_pct'] for s in ok]):.0f} %; "
          f"tool {'laser spot ' + str(round(args.laser_dist * 1000)) + ' mm past the pointer' if args.laser else str(round(args.tool * 1000)) + ' mm'}, model scale {args.model_scale}, noise {not args.no_noise}, "
          f"detect {args.detect}, picture correction {args.servo_mode if servo_on else 'off'}, laser {args.laser}, model {args.model}"
          + (f"; tool to the work least {min(s['clear_pass_mm'] for s in ok):.1f} mm in the passes" if TOOL_MODEL else "")
          + (f"; laser spot seen by the arm camera in {n_spot_seen}/{n_spot_checks} looks during the passes" if args.laser else "")
          + (f"; joint2 held at {args.freeze_j2:+.3f} rad" if args.freeze_j2 is not None else ""), flush=True)
else:
    print(f"WELD_END 0/{args.trials} passes run", flush=True)
os._exit(0)
