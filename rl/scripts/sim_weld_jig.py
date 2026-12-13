#!/usr/bin/env python3
"""Laser "weld" of the team's jig (design C) with the feet planted: measure with depth, IK, follow (12/12).

  ./rospider rl rl/scripts/sim_weld_jig.py [--trials 6] [--rough 0.03] [--name jw1] [--video]

Why this way (docs/design/final-plan.md 8.27). With joint2 held upright (its servo is out) the laser
spot reaches the seam only 0.18-0.34 m ahead of base_link, and from there the arm camera is
0.11-0.28 m from the seam: inside the depth camera's 0.3 m, and too close for the colour picture
to be trusted (the user, 12/12). Walking in after a look from further back brings the walk's error
into the weld. A hexapod can move its body 10 cm forward and back with all six feet planted
(leg kinematics, joint limits only), so the robot stands once and does not step again:

  1. arrive        stand in front of the jig, off by --arrive (x, y [m], yaw [deg]; a walk's error)
  2. body back     the body moves --back along its x with the feet planted (leg IK from the
                   commanded angles)
  3. look          the arm to a view pose for the seam where it is expected; the depth picture
                   (nothing nearer than 0.3 m, noise of rsp_arm.seam.add_depth_noise); two planes
                   -> the seam (rsp_arm.seam.detect_fillet), put into base_link with the camera
                   pose of the arm MODEL at the commanded angles
  4. body forward  to the weld place, 4-10 cm ahead of where it stood (of these the one that gives
                   the longest reachable piece). First run (12/12): standing 0.31 m from the seam and
                   looking from 9 cm back put the camera 0.30-0.31 m from it; 70-90 % of the depth
                   picture was nearer than 0.3 m and no seam was found. Now 0.36 m and 10 cm back
  5. how far       the body's move is taken from the legs, not from the command: the feet stay
                   where they are, so the move is the rigid transform between the feet seen
                   from the body before and after (Kabsch), from joint READBACK (0.24 deg ticks,
                   --readback_noise ticks of noise). Leg sag under load is in it, slip is not
  6. plan          the reachable piece of the seam, rsp_arm.weld.plan_weld with joint2 held
  7. follow        the plan at --rate Hz, the laser on; the spot is where the beam meets the
                   jig's L plate (true geometry); judged against the TRUE seam in the world

The terrain: flat, or --rough h: blocks of 9 cm with heights 0..h under the robot (not under the
jig). The jig stands on the floor at its height H (--H range), turned +-8 deg, and the robot stands
in front of a random piece of it (the 400 mm seam needs 2-3 places; one per trial here).
--j2_err d: the simulated joint2 is held d degrees off the 0 the model assumes (an uncalibrated
mock-up). The bead (rsp_rl weld_fx) is drawn where the laser spot passes; nothing is welded.

Printed: `JIGWELD <i>: ...` per trial and `JIGWELD_END ...`; data/outputs/weld/<name>.txt, the arm
camera's view of trial 1 <name>_view.png, with --video data/videos/weld_<name>.mp4.
Not modelled: foot slip on real ground, the jig's ArUco markers, the colour picture, the laser
spot correction (sim_weld.py --servo_mode dot), servo backlash.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--trials", type=int, default=6)
parser.add_argument("--name", default="jw")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--rough", type=float, default=0.0, help="block heights 0..this under the robot [m]; 0 = flat")
parser.add_argument("--H", default="0.13,0.30", help="seam height range [m]")
parser.add_argument("--stand", type=float, default=0.36, help="seam ahead of base_link where the robot stands, nominal [m]")
parser.add_argument("--back", type=float, default=0.10, help="body moved back for the look [m]")
parser.add_argument("--arrive", default="0.02,0.02,5", help="arrival error, uniform +-: x, y [m], yaw [deg]")
parser.add_argument("--readback_noise", type=float, default=1.0, help="leg joint readback noise [ticks, uniform +-half]")
parser.add_argument("--imu", type=int, default=2, help="0: the body's move all from the legs; 1: its turn from the IMU, the shift from the legs; 2: from the legs unless legs and IMU disagree by more than --slip_deg (a foot slid), then as 1. 12/12: 1 made flat ground worse (IMU noise 0.2-0.3 deg against the legs' 0.03-0.13 deg)")
parser.add_argument("--imu_tilt", type=float, default=0.2, help="IMU tilt noise [deg]")
parser.add_argument("--imu_yaw", type=float, default=0.3, help="gyro yaw noise over a move [deg]")
parser.add_argument("--slip_deg", type=float, default=1.0, help="legs and IMU disagreeing by more: a foot slid")
parser.add_argument("--dot", default="", help="seam keypoint model (weld_seam_train.py, e.g. data/outputs/weld/yolo/jigseam1/weights/best.pt): "
                    "during the pass the laser's red spot is found in the arm camera's colour picture and put onto the seam's line "
                    "found by the model in the same picture (sim_weld.py --servo_mode dot)")
parser.add_argument("--dot_hz", type=float, default=5.0)
parser.add_argument("--dot_gain", type=float, default=0.5)
parser.add_argument("--dot_conf", type=float, default=0.3)
parser.add_argument("--dot_px", type=float, default=40.0, help="a look with the spot further from the line than this is not used [px]")
parser.add_argument("--dot_step", type=float, default=0.002, help="most one look moves the tip [m]")
parser.add_argument("--dot_max", type=float, default=0.010, help="most the whole correction moves the tip [m]")
parser.add_argument("--j2_err", type=float, default=0.0, help="simulated joint2 off the model's 0 [deg]")
parser.add_argument("--fwd", default="0.06,0.08,0.10,0.04", help="weld places tried, ahead of where the robot stood [m]")
parser.add_argument("--speed", type=float, default=0.010)
parser.add_argument("--rate", type=float, default=20.0)
parser.add_argument("--no_noise", action="store_true")
parser.add_argument("--move_secs", type=float, default=8.0, help="time of each body move [s]. 12/12: 2 s let all feet slide 23-28 mm back on the 18 cm move (the legs lag their commands unevenly), 6 s 3.4 mm; friction 1.0 instead of 0.5 at 2 s still 17.6 mm")
parser.add_argument("--friction", type=float, default=0.5, help="ground and block friction (static = dynamic)")
parser.add_argument("--video", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src/rsp_arm"), str(REPO / "rl/source/rsp_rl/rsp_rl/tasks")]
from leg_kin import LEGS, PARTS, LegKinematics  # noqa: E402
from rsp_arm.kinematics import ARM_JOINTS, Arm  # noqa: E402
from rsp_arm.seam import Seam, SeamParams, add_depth_noise, depth_to_points, detect_fillet  # noqa: E402
from rsp_arm.weld import PASS, WeldParams, plan_weld, view_pose  # noqa: E402
from weld_fx import WeldFx  # noqa: E402
from rsp_arm.seam_image import fit_line  # noqa: E402

yolo = None
if args.dot:
    sys.path.insert(0, str(REPO / "data/pydeps"))
    from ultralytics import YOLO
    yolo = YOLO(args.dot if os.path.isabs(args.dot) else str(REPO / args.dot))


def find_red(bgr):
    """the laser's spot: the centre of the largest blob of red excess R - max(G, B), or None"""
    r = bgr[..., 2].astype(int) - np.maximum(bgr[..., 0], bgr[..., 1]).astype(int)
    m = (r > 60).astype(np.uint8)
    if m.sum() < 3:
        return None
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return cen[k] if st[k, cv2.CC_STAT_AREA] >= 3 else None

MODEL = "rospider_laser_v18"
URDF = REPO / "src/rsp_description/urdf" / f"{MODEL}.urdf"
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
JIG = json.loads((REPO / "data/assets/weld_jig/jig.json").read_text())
TICK = math.radians(0.24)
W, H, HFOV = 640, 400, 1.288
K = (W / 2 / math.tan(HFOV / 2), W / 2 / math.tan(HFOV / 2), (W - 1) / 2, (H - 1) / 2)
FOOT_Z, BASE_H = 0.11609, 0.077               # base_footprint -> base_link; base_link above the floor standing
RPT = math.radians(240.0) / 1000
WALK2 = np.array([(HW["arm_walk2_pulses"][j] - 500) * RPT for j in ARM_JOINTS])
X0, X1 = (v / 1000 for v in JIG["seam_x"])
PT, FACE, H0 = JIG["plate_t"] / 1000, JIG["face"] / 1000, JIG["H0"] / 1000
H_LO, H_HI = (float(v) for v in args.H.split(","))
SITE_GAP = 4.0
rng = np.random.default_rng(args.seed)
dev = "cuda:0"
PHYS_DT = 0.005
sub = max(1, int(round(1.0 / (args.rate * PHYS_DT))))


def rpy(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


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


def T_of(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


# ---------------------------------------------------------------- scene
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYS_DT, device=dev))
_gp = sim_utils.GroundPlaneCfg(physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=args.friction, dynamic_friction=args.friction))
_gp.func("/World/ground", _gp)
sim_utils.DomeLightCfg(intensity=900.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=900.0))
sim_utils.DistantLightCfg(intensity=1200.0).func("/World/sun", sim_utils.DistantLightCfg(intensity=1200.0))
stage = omni.usd.get_context().get_stage()


def read_stl(path):
    data = Path(path).read_bytes()
    n = int.from_bytes(data[80:84], "little")
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3).astype(np.float64) / 1000.0


V_STATIC = read_stl(REPO / "data/assets/weld_jig/jig_static.stl")
V_MOVING = read_stl(REPO / "data/assets/weld_jig/jig_moving_H130.stl")


def mesh(path, verts, colour):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(verts) // 3)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(verts)))))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    mat = UsdShade.Material.Define(stage, path + "_mat")
    sh = UsdShade.Shader.Define(stage, path + "_mat/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)


R0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # jig x -> robot -y, jig -y (open side) -> toward the robot
SITES = []
for i in range(args.trials):
    O = np.array([i * SITE_GAP, 0.0, 0.0])
    Hs = rng.uniform(H_LO, H_HI)
    seg = rng.uniform(-0.12, 0.12)                       # the robot stands in front of this point of the seam (from its middle)
    yaw_j = math.radians(rng.uniform(-8, 8))
    Rj = rpy(0, 0, yaw_j) @ R0
    # the seam's point at jig x = 0.2 + seg is args.stand ahead of the nominal stand O
    tj = O + np.array([args.stand, 0.0, 0.0]) - Rj @ np.array([(X0 + X1) / 2 + seg, 0.0, 0.0])
    grey = float(rng.uniform(0.3, 0.6))
    mesh(f"/World/site{i}/jig_static", V_STATIC @ Rj.T + tj, (grey, grey, grey))
    mesh(f"/World/site{i}/jig_moving", V_MOVING @ Rj.T + tj + np.array([0, 0, Hs - H0]), (grey, grey, grey))
    blocks = []
    if args.rough > 0:
        for bx in np.arange(-0.31, 0.27, 0.09):
            for by in np.arange(-0.36, 0.37, 0.09):
                c = O + np.array([bx, by, 0.0])
                pj = Rj.T @ (c - tj)                          # keep clear of the jig's base (jig y > -0.12)
                if pj[1] > -0.125 and -0.03 < pj[0] < 0.43:
                    continue
                h = float(rng.uniform(0.0, args.rough))
                if h < 0.003:
                    continue
                cfg = sim_utils.CuboidCfg(size=(0.088, 0.088, h), collision_props=sim_utils.CollisionPropertiesCfg(),
                                          physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=args.friction, dynamic_friction=args.friction),
                                          visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.40, 0.33)))
                cfg.func(f"/World/site{i}/block_{len(blocks)}", cfg, translation=(float(c[0]), float(c[1]), h / 2))
                blocks.append(h)
    SITES.append({"O": O, "H": Hs, "seg": seg, "Rj": Rj, "tj": tj, "top": max(blocks, default=0.0)})

KP2, KD2 = 1e5, 1e3                                      # the rigid mock-up at joint2
robot = Articulation(ArticulationCfg(
    prim_path="/World/robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(REPO / "data/usd" / f"{MODEL}.usd"), activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=False, enabled_self_collisions=False, solver_position_iteration_count=16,
            solver_velocity_iteration_count=2)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, BASE_H + 0.02 - FOOT_Z + 0.12), joint_pos=dict(HW["stance"])),
    actuators={
        "legs": ImplicitActuatorCfg(joint_names_expr=["coxa_.*", "femur_.*", "tibla_.*"], effort_limit_sim=2.45,
                                    velocity_limit_sim=5.82, stiffness=100.0, damping=2.0, armature=0.01),
        "arm_big": ImplicitActuatorCfg(joint_names_expr=["joint1", "joint2"], effort_limit_sim={"joint1": 1.96, "joint2": 1e4},
                                       velocity_limit_sim=5.82, stiffness={"joint1": 100.0, "joint2": KP2},
                                       damping={"joint1": 2.0, "joint2": KD2}, armature=0.01),
        "arm_small": ImplicitActuatorCfg(joint_names_expr=["joint3", "joint4", "joint5"], effort_limit_sim=1.18,
                                         velocity_limit_sim=5.24, stiffness=100.0, damping=2.0, armature=0.005),
        "gripper": ImplicitActuatorCfg(joint_names_expr=["r_joint"], effort_limit_sim=1.18, velocity_limit_sim=5.24,
                                       stiffness=20.0, damping=0.5, armature=0.002),
    }))
R_OPT = rpy(-math.pi / 2, 0.0, -math.pi / 2)
FOCAL = 10.0
arm_cam = Camera(CameraCfg(
    prim_path="/World/robot/depth_cam_link/weld_cam", update_period=0.0, height=H, width=W,
    data_types=["distance_to_image_plane", "rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=2 * FOCAL * math.tan(HFOV / 2), clipping_range=(0.02, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=rot_to_quat(R_OPT), convention="ros")))
view_cam = None
if args.video:
    view_cam = Camera(CameraCfg(
        prim_path="/World/view_cam", update_period=0.0, height=540, width=960, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world")))
spot_cfg = sim_utils.SphereCfg(radius=0.002, visual_material=sim_utils.PreviewSurfaceCfg(
    diffuse_color=(1.0, 0.02, 0.02), emissive_color=(6.0, 0.1, 0.1)))
spot_cfg.func("/World/laser_spot", spot_cfg, translation=(0.0, 0.0, -1.0))
sim.reset()

names = robot.joint_names
arm_ids = [names.index(n) for n in ARM_JOINTS]
leg_ids = {L: [names.index(f"{p}_{L}_joint") for p in PARTS] for L in LEGS}
base_id = robot.find_bodies("base_link")[0][0]
link5_id = robot.find_bodies("link5")[0][0]
cam_link_id = robot.find_bodies("depth_cam_link")[0][0]
import xml.etree.ElementTree as ET  # noqa: E402
_j = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
_g = np.array([float(v) for v in _j["gripper_joint"].find("origin").get("xyz").split()])
_e = np.array([float(v) for v in _j["laser_exit_joint"].find("origin").get("xyz").split()])
LASER_X, LASER_EXIT = float(_g[0]), float(_g[2] + _e[2])
LEG_LIM = {}
for jn, j in _j.items():
    lim = j.find("limit")
    if lim is not None and j.get("type") == "revolute":
        LEG_LIM[jn] = (float(lim.get("lower")), float(lim.get("upper")))
arm = Arm(URDF, tip="laser_spot_link")
arm.freeze(1, 0.0, pitch_tol_deg=40.0)             # the plan's pitch search is +-30 deg around the corner's bisector
cam_model = Arm(URDF, tip="depth_cam_frame")
cam_model.freeze(1, 0.0)
# leg_kin walks base_link -> coxa directly; rospider_laser_v18 has a fixed leg_center_<leg> link between
# them that carries the offset (12/12: with this URDF the model put the feet ~10 cm off and the feet slid
# 22 mm while the body moved). rospider_walk2 has the same legs with the offset merged into the coxa joint.
legk = LegKinematics(REPO / "src/rsp_description/urdf/rospider_walk2.urdf")
J2_TRUE = math.radians(args.j2_err)
target = robot.data.default_joint_pos.clone()
target[0, names.index("r_joint")] = 0.25               # the jaw at ON: the laser is lit
target[0, arm_ids] = torch.tensor(WALK2, dtype=torch.float32, device=dev)
target[0, names.index("joint2")] = J2_TRUE


def pose(body_id) -> np.ndarray:
    return T_of(quat_to_rot(robot.data.body_quat_w[0, body_id].tolist()), robot.data.body_pos_w[0, body_id].cpu().numpy())


frames, writer = [], None


def step(n: int, video=False):
    global writer
    for _ in range(n):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(PHYS_DT)
    if video and view_cam is not None:
        show_spot(laser_spot()[0])
        sim.render()
        view_cam.update(PHYS_DT * n)
        frame = view_cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        if writer is None:
            import imageio_ffmpeg
            out = REPO / "data/videos" / f"weld_{args.name}.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                       "-s", "960x540", "-r", "10", "-i", "-", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
        writer.stdin.write(frame.tobytes())


def set_arm(q):
    """arm target, rounded to ticks; joint2 stays where the mock-up holds it"""
    q = np.round(np.asarray(q, float) / TICK) * TICK
    target[0, arm_ids] = torch.tensor(q, dtype=torch.float32, device=dev)
    target[0, names.index("joint2")] = J2_TRUE


def move_arm(q_from, q_to, secs, video=False):
    for s in np.linspace(0.0, 1.0, max(2, int(secs * args.rate))):
        s = 10 * s**3 - 15 * s**4 + 6 * s**5
        set_arm(np.asarray(q_from) + s * (np.asarray(q_to) - np.asarray(q_from)))
        step(sub, video)


# ---------------------------------------------------------------- legs: body moves with the feet planted
def leg_cmd() -> dict:
    return {L: target[0, leg_ids[L]].cpu().numpy().astype(float) for L in LEGS}


def leg_readback() -> dict:
    q = robot.data.joint_pos[0].cpu().numpy()
    out = {}
    for L in LEGS:
        v = q[leg_ids[L]]
        out[L] = np.round(v / TICK + rng.uniform(-0.5, 0.5, 3) * args.readback_noise) * TICK
    return out


def leg_ik(L, p, q):
    q = q.copy()
    for _ in range(40):
        e = p - legk.foot(L, q)
        if np.abs(e).max() < 1e-6:
            break
        q = q + np.linalg.solve(legk.jacobian(L, q) + 1e-9 * np.eye(3), e)
    ok = np.abs(p - legk.foot(L, q)).max() < 1e-4
    for k, part in enumerate(PARTS):
        lo, hi = LEG_LIM[f"{part}_{L}_joint"]
        ok = ok and lo + 0.03 < q[k] < hi - 0.03
    return q, ok


def body_move(dx: float, secs: float = 2.0, video=False) -> bool:
    """move the body dx along its own x with the feet where the COMMANDED angles put them"""
    q0 = leg_cmd()
    F = {L: legk.foot(L, q0[L]) for L in LEGS}
    qs = dict(q0)
    for s in np.linspace(0.0, 1.0, max(2, int(secs * args.rate))):
        s = 10 * s**3 - 15 * s**4 + 6 * s**5
        for L in LEGS:
            q, ok = leg_ik(L, F[L] - np.array([s * dx, 0.0, 0.0]), qs[L])
            if not ok:
                return False
            qs[L] = q
            target[0, leg_ids[L]] = torch.tensor(q, dtype=torch.float32, device=dev)
        step(sub, video)
    step(int(0.6 / PHYS_DT), video)
    return True


def feet_world() -> np.ndarray:
    """the feet in the world from the TRUE joint angles and body pose (for judging slip only)"""
    q = robot.data.joint_pos[0].cpu().numpy()
    Tb = pose(base_id)
    return np.stack([Tb[:3, :3] @ legk.foot(L, q[leg_ids[L]]) + Tb[:3, 3] for L in LEGS])


def kabsch(A, B):
    """R, t with R a + t ~ b"""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt_ = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt_.T @ U.T))])
    R = Vt_.T @ D @ U.T
    return R, cb - R @ ca


def feet(qd) -> np.ndarray:
    return np.stack([legk.foot(L, qd[L]) for L in LEGS])


# ---------------------------------------------------------------- the laser and the jig
def laser_ray():
    T5 = pose(link5_id)
    return T5[:3, 3] + T5[:3, :3] @ np.array([LASER_X, 0.0, LASER_EXIT]), T5[:3, 2]


def laser_spot(site=None):
    """where the beam meets the L plate (world) and which face, or (None, '')"""
    site = site or CUR
    if site is None:
        return None, ""
    o, d = laser_ray()
    Rj, tj, Hs = site["Rj"], site["tj"], site["H"]
    o_j, d_j = Rj.T @ (o - tj), Rj.T @ d
    best = (None, "")
    bk = np.inf
    # shelf top z = H (x 0..0.4, y -0.1..0); wall face y = 0 (x 0..0.4, z H..H+0.1)
    for ax, val, lim in ((2, Hs, ((0, X0, X1), (1, -FACE, 0.0))), (1, 0.0, ((0, X0, X1), (2, Hs, Hs + FACE)))):
        if abs(d_j[ax]) < 1e-9:
            continue
        k = (val - o_j[ax]) / d_j[ax]
        if k <= 0 or k >= bk:
            continue
        p = o_j + k * d_j
        if all(lo - 1e-6 <= p[a] <= hi + 1e-6 for a, lo, hi in lim):
            bk, best = k, (Rj @ p + tj, "shelf" if ax == 2 else "wall")
    return best


def show_spot(p):
    ops = {op.GetOpName(): op for op in UsdGeom.Xformable(stage.GetPrimAtPath("/World/laser_spot")).GetOrderedXformOps()}
    ops["xformOp:translate"].Set(Gf.Vec3d(*([0.0, 0.0, -1.0] if p is None else [float(v) for v in p])))


def picture():
    show_spot(laser_spot()[0])
    sim.render()
    arm_cam.update(PHYS_DT, force_recompute=True)
    bgr = np.ascontiguousarray(arm_cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)[..., ::-1])
    depth = arm_cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy().astype(float)
    depth[~np.isfinite(depth)] = 0.0
    return bgr, depth


def seam_world(site) -> Seam:
    Rj, tj, Hs = site["Rj"], site["tj"], site["H"]
    a, b = Rj @ np.array([X0, 0.0, Hs]) + tj, Rj @ np.array([X1, 0.0, Hs]) + tj
    n1, n2 = np.array([0.0, 0.0, 1.0]), Rj @ np.array([0.0, -1.0, 0.0])
    return Seam(a, b, (b - a) / np.linalg.norm(b - a), (n1, n2), (n1 + n2) / np.linalg.norm(n1 + n2), 90.0, 0.0, 0)


def dist_to_line(p, s: Seam) -> float:
    r = p - s.a
    return float(np.linalg.norm(r - (r @ s.direction) * s.direction))


def reachable_piece(seam_b: Seam, step_m=0.01):
    """the longest run of the seam (base_link) whose points the laser spot reaches with the tool aiming down"""
    n = max(2, int(seam_b.length / step_m) + 1)
    ok = []
    for s in np.linspace(0.0, 1.0, n):
        p = seam_b.a + s * (seam_b.b - seam_b.a)
        good = False
        for q0 in (WALK2, np.array([0.0, 0.0, -0.6, -0.9, 0.0]), np.array([0.0, 0.0, -1.2, -0.3, 0.0]), np.array([0.0, 0.0, 0.3, -1.5, 0.0])):
            q, okk = arm.ik(p, math.radians(45), q0.copy())
            if okk and math.radians(5) <= arm.pose(q)[3] <= math.radians(80):
                good = True
                break
        ok.append(good)
    best, cur = (0, -1), None
    for k, g in enumerate(ok + [False]):
        if g and cur is None:
            cur = k
        if not g and cur is not None:
            if k - 1 - cur > best[1] - best[0]:
                best = (cur, k - 1)
            cur = None
    if best[1] <= best[0]:
        return None
    s0, s1 = best[0] / (n - 1), best[1] / (n - 1)
    a, b = seam_b.a + s0 * (seam_b.b - seam_b.a), seam_b.a + s1 * (seam_b.b - seam_b.a)
    return Seam(a, b, seam_b.direction, seam_b.normals, seam_b.bisector, seam_b.angle_deg, seam_b.rms, seam_b.n_support, dict(seam_b.info))


# ---------------------------------------------------------------- trials
OUT = REPO / "data/outputs/weld"
OUT.mkdir(parents=True, exist_ok=True)
ax_, ay_, ayaw_ = (float(v) for v in args.arrive.split(","))
rows, stats = [], []
CUR = None
for i, site in enumerate(SITES):
    CUR = None
    tag = f"JIGWELD {i + 1}: H {site['H'] * 1000:.0f} mm, rough {args.rough * 100:.1f} cm (blocks to {site['top'] * 1000:.0f} mm); "
    # 1. arrive: dropped onto the ground or the blocks in the walking pose, off by the arrival error
    ex, ey, eyaw = rng.uniform(-ax_, ax_), rng.uniform(-ay_, ay_), math.radians(rng.uniform(-ayaw_, ayaw_))
    root = robot.data.default_root_state.clone()
    root[0, 0], root[0, 1] = float(site["O"][0] + ex), float(site["O"][1] + ey)
    root[0, 2] = float(site["top"] + BASE_H + 0.02 - FOOT_Z + 0.0)
    root[0, 3:7] = torch.tensor([math.cos(eyaw / 2), 0.0, 0.0, math.sin(eyaw / 2)], device=dev)
    robot.write_root_pose_to_sim(root[:, :7])
    robot.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:]))
    jp = robot.data.default_joint_pos.clone()
    jp[0, arm_ids] = torch.tensor(WALK2, dtype=torch.float32, device=dev)
    jp[0, names.index("joint2")] = J2_TRUE
    jp[0, names.index("r_joint")] = 0.25
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    target[:] = jp
    step(int(2.5 / PHYS_DT))
    Tb0 = pose(base_id)
    tilt = math.degrees(math.acos(min(1.0, Tb0[2, 2])))
    tag += f"arrived {ex * 1000:+.0f}/{ey * 1000:+.0f} mm {math.degrees(eyaw):+.1f} deg, body {Tb0[2, 3] * 1000:.0f} mm up, tilt {tilt:.1f} deg; "
    if view_cam is not None:
        sw = seam_world(site)
        mid = (sw.a + sw.b) / 2
        eye = site["O"] + np.array([0.05, -0.55, 0.40])
        view_cam.set_world_poses_from_view(torch.tensor([eye], device=dev, dtype=torch.float32),
                                           torch.tensor([mid + np.array([-0.08, 0.0, -0.03])], device=dev, dtype=torch.float32))
        fx = WeldFx(sw.a, sw.b, sw.bisector, root=f"/World/WeldFx{i}", tool=(LASER_X, 0.0, LASER_EXIT - 0.08 + 0.05), reach=0.004, seed=i)
        UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/WeldFx{i}/torch")).MakeInvisible()
    else:
        sw = seam_world(site)
        fx = None

    # 2. body back
    ok_back = body_move(-args.back, args.move_secs, video=True)
    if not ok_back:
        rows.append(tag + "body could not move back (leg IK)")
        print(rows[-1], flush=True)
        continue
    q_legs_look = leg_readback()
    Tb1 = pose(base_id)
    feet_w1 = feet_world()
    # 3. look: the seam where it is expected (the jig's H is known to +-1 cm; the body's height over the floor is not)
    H_exp = site["H"] + rng.normal(0, 0.01)
    up_b = Tb1[:3, :3].T @ np.array([0.0, 0.0, 1.0]) + rng.normal(0, math.radians(0.5), 3)      # the IMU's gravity
    up_b /= np.linalg.norm(up_b)
    z_exp = H_exp - BASE_H
    want_b = np.array([args.stand + args.back, 0.0, z_exp])
    v = view_pose(cam_model, want_b, min_dist=0.30, max_miss=0.04, step=0.08, down_deg=(0.0, 85.0), clear=(-1.0, 0.0))
    if v is None:
        rows.append(tag + "no view pose")
        print(rows[-1], flush=True)
        continue
    q_view = np.array([*v[0], 0.0])
    move_arm(WALK2, q_view, 2.0, video=True)
    step(int(0.5 / PHYS_DT))
    bgr, depth = picture()
    d_noisy = np.where(depth >= 0.30, depth, 0.0) if args.no_noise else add_depth_noise(depth, rng)
    pc, Rc = cam_model.fk(np.round(q_view / TICK) * TICK)
    T_cam = T_of(Rc, pc)
    want_c = Rc.T @ (want_b - pc)

    def at_height(p0_c, v_c, tol=0.05 + args.rough):
        p_b, v_b = pc + Rc @ p0_c, Rc @ v_c
        return abs(p_b @ up_b - z_exp) < tol and abs(v_b @ up_b) < 0.25

    why = []
    s_cam = detect_fillet(depth_to_points(d_noisy, K), SeamParams(seed=args.seed + i), why=why, expected=(want_c, 0.15), accept=at_height)
    if i == 0:
        dimg = np.clip(depth / 0.8 * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(str(OUT / f"{args.name}_view.png"), np.hstack([bgr, cv2.cvtColor(dimg, cv2.COLOR_GRAY2BGR)]))
    true_b1 = sw.moved(np.linalg.inv(Tb1))
    if s_cam is None:
        rows.append(tag + f"NO SEAM ({why[0] if why else '?'}; depth valid {np.mean(d_noisy > 0) * 100:.0f} %, camera {v[2]:.2f} m)")
        print(rows[-1], flush=True)
        move_arm(q_view, WALK2, 1.5)
        continue
    seam_b1 = s_cam.moved(T_cam)
    det_err = max(dist_to_line(p, true_b1) for p in (seam_b1.a, seam_b1.b))
    det_ang = math.degrees(math.acos(min(1.0, abs(seam_b1.direction @ true_b1.direction))))
    tag += f"looked from {v[2]:.2f} m: seam {det_err * 1000:.1f} mm, {det_ang:.1f} deg off, {seam_b1.length * 1000:.0f} mm long; "

    # 4. body forward: of a few weld places, the one that reaches the longest piece (predicted with the COMMANDED move)
    best = None
    for dxw in (float(v) for v in args.fwd.split(",")):
        Tm = np.eye(4)
        Tm[0, 3] = -(args.back + dxw)                    # points in the look frame -> the weld frame (body moved +back+dxw)
        piece = reachable_piece(seam_b1.moved(Tm))
        if piece is not None and (best is None or piece.length > best[1].length + 0.01):
            best = (dxw, piece)
    if best is None:
        rows.append(tag + "no part of the seam in reach from any weld place")
        print(rows[-1], flush=True)
        move_arm(q_view, WALK2, 1.5)
        continue
    dxw = best[0]
    move_arm(q_view, WALK2, 1.5, video=True)
    ok_fwd = body_move(args.back + dxw, args.move_secs, video=True)
    if not ok_fwd:
        rows.append(tag + "body could not move forward (leg IK)")
        print(rows[-1], flush=True)
        continue
    # 5. how far the body moved: from the legs' readback (feet planted)
    q_legs_weld = leg_readback()
    F1, F2 = feet(q_legs_look), feet(q_legs_weld)
    Rm, tm = kabsch(F1, F2)
    Tb2 = pose(base_id)
    T_21_true = np.linalg.inv(Tb2) @ Tb1
    R_imu = T_21_true[:3, :3] @ rpy(*(math.radians(v) for v in rng.normal(0, [args.imu_tilt, args.imu_tilt, args.imu_yaw])))
    leg_vs_imu = math.degrees(math.acos(min(1.0, (np.trace(Rm.T @ R_imu) - 1) / 2)))
    if args.imu == 1 or (args.imu == 2 and leg_vs_imu > args.slip_deg):
        # the turn from the IMU (tilt from gravity, yaw from the gyro over the move's few seconds); the
        # shift from the feet with that turn: a foot that slid turns the leg estimate, and at 0.3 m from
        # the body 1 deg is 5 mm (12/12 rough runs: the legs' turn was 1-9 deg off)
        Rm = R_imu
        tm = (F2 - F1 @ Rm.T).mean(axis=0)
    T_21 = T_of(Rm, tm)
    slip = np.linalg.norm(feet_world() - feet_w1, axis=1)
    tag += (f"feet slid {slip.mean() * 1000:.1f} mm (most {slip.max() * 1000:.1f}); legs and IMU disagree by {leg_vs_imu:.2f} deg"
            f"{' (SLIP SUSPECTED)' if leg_vs_imu > args.slip_deg else ''}; ")
    mv_err = np.linalg.norm(T_21[:3, 3] - T_21_true[:3, 3])
    rot_err = math.degrees(math.acos(min(1.0, (np.trace(T_21[:3, :3].T @ T_21_true[:3, :3]) - 1) / 2)))
    tag += (f"body moved {np.linalg.norm(T_21_true[:3, 3]) * 1000:.0f} mm, legs say {mv_err * 1000:.1f} mm / {rot_err:.2f} deg off; ")
    seam_b2 = seam_b1.moved(T_21)
    # 6. plan the reachable piece
    piece = reachable_piece(seam_b2)
    if piece is None or piece.length < 0.03:
        rows.append(tag + "nothing in reach after the move")
        print(rows[-1], flush=True)
        continue
    for _ in range(4):                    # the approach and retract at the ends may be out of reach: shorten the piece
        plan = plan_weld(arm, piece, WeldParams(speed=args.speed, rate=args.rate, standoff=0.0), q_start=WALK2)
        if plan.ok or piece.length < 0.08:
            break
        d_ = piece.direction * 0.015
        piece = Seam(piece.a + d_, piece.b - d_, piece.direction, piece.normals, piece.bisector, piece.angle_deg, piece.rms,
                     piece.n_support, dict(piece.info))
    if not plan.ok:
        rows.append(tag + f"piece {piece.length * 1000:.0f} mm: NOT RUN ({plan.reason})")
        print(rows[-1], flush=True)
        continue
    # 7. follow, laser on; the spot judged against the true seam (world)
    CUR = site
    move_arm(WALK2, plan.Q[0], 2.0, video=True)
    spots, faces, t = [], [], 0.0
    corr, q_prev, n_fix, n_lost, k_pass = np.zeros(3), None, 0, 0, 0
    every = max(1, int(round(args.rate / args.dot_hz)))
    for k, (q, ph) in enumerate(zip(plan.Q, plan.phase)):
        if ph == PASS and yolo is not None:
            if k_pass % every == 0:
                img, _ = picture()
                pc_n, Rc_n = cam_model.fk(q)                    # the camera where the plan has it
                tip_c = Rc_n.T @ (arm.fk(q)[0] - pc_n)
                res = yolo.predict(img, verbose=False, conf=args.dot_conf)[0]
                spot_px = find_red(img)
                off_px = None
                if len(res.boxes) and spot_px is not None:
                    p0_, n_ = fit_line(res.keypoints.xy[int(res.boxes.conf.argmax())].cpu().numpy())
                    off_px = float((spot_px - p0_) @ n_)
                # a look is used only when the spot is near the line (12/13: without this a misread line or
                # spot pulled the correction 31 mm off on flat ground); each look moves the tip at most
                # --dot_step, the sum stays within --dot_max
                if off_px is not None and abs(off_px) <= args.dot_px:
                    step_ = args.dot_gain * (Rc_n @ np.array([n_[0], n_[1], 0.0])) * (-off_px * tip_c[2] / K[0])
                    m_ = np.linalg.norm(step_)
                    if m_ > args.dot_step:
                        step_ *= args.dot_step / m_
                    corr = corr + step_
                    m_ = np.linalg.norm(corr)
                    if m_ > args.dot_max:
                        corr *= args.dot_max / m_
                    n_fix += 1
                else:
                    n_lost += 1
            k_pass += 1
            q_new, ok_ = arm.ik(arm.fk(q)[0] + corr, plan.pitch, q if q_prev is None else q_prev)
            q = q_new if ok_ else q
            q_prev = q
        set_arm(q)
        step(sub, video=(k % 2 == 0))
        t += sub * PHYS_DT
        if ph == PASS:
            sp, face = laser_spot()
            spots.append(sp)
            faces.append(face)
            if fx is not None:
                T5 = pose(link5_id)
                fx.update(t, sub * PHYS_DT, T5[:3, 3], rot_to_quat(T5[:3, :3]), sp is not None)
                if k % 10 == 0:
                    fx.cool(t)
        elif fx is not None and fx.arc_was:
            T5 = pose(link5_id)
            fx.update(t, sub * PHYS_DT, T5[:3, 3], rot_to_quat(T5[:3, :3]), False)
    move_arm(plan.Q[-1], WALK2, 2.0, video=True)
    on = [p for p in spots if p is not None]
    if not on:
        rows.append(tag + "the beam never met the plate")
        print(rows[-1], flush=True)
        continue
    d = np.array([dist_to_line(p, sw) for p in on])
    al = np.array([(p - sw.a) @ sw.direction for p in on])
    bins = np.zeros(int(sw.length / 0.001) + 1, bool)
    good = d < 0.002
    for k in np.flatnonzero(good[:-1] & good[1:]):
        lo, hi = sorted((al[k], al[k + 1]))
        bins[max(0, int(lo / 0.001)):int(hi / 0.001) + 1] = True
    st = {"rms": float(np.sqrt(np.mean(d**2)) * 1000), "max": float(d.max() * 1000), "cover_mm": float(bins.sum()),
          "piece_mm": piece.length * 1000, "det": det_err * 1000, "mv": mv_err * 1000, "tilt": tilt}
    stats.append(st)
    rows.append(tag + f"piece {piece.length * 1000:.0f} mm, pitch {math.degrees(plan.pitch):.0f} deg; LASER SPOT {st['rms']:.2f} mm RMS "
                      f"(max {st['max']:.2f}) from the true seam, within 2 mm over {st['cover_mm']:.0f} mm; on the plate "
                      f"{len(on) / len(spots) * 100:.0f} % of the pass" + (f"; bead: {fx.summary()}" if fx is not None else "")
                      + (f"; dot correction {n_fix} looks ({n_lost} not used: no spot, no line or the spot too far from it), last {np.linalg.norm(corr) * 1000:.1f} mm" if yolo is not None else ""))
    print(rows[-1], flush=True)

if writer is not None:
    writer.stdin.close()
    writer.wait()
(OUT / f"{args.name}.txt").write_text("\n".join(rows) + "\n")
if stats:
    def med(k):
        return float(np.median([s[k] for s in stats]))
    print(f"JIGWELD_END {len(stats)}/{args.trials} passes; laser spot RMS median {med('rms'):.2f} mm (worst "
          f"{max(s['rms'] for s in stats):.2f}), max median {med('max'):.2f}; within 2 mm over {med('cover_mm'):.0f} mm per place "
          f"(piece {med('piece_mm'):.0f} mm); seam from depth {med('det'):.1f} mm off; body move from the legs {med('mv'):.1f} mm off; "
          f"rough {args.rough}, IMU mode {args.imu}, dot correction {bool(args.dot)}, joint2 off by {args.j2_err} deg, readback noise {args.readback_noise} ticks", flush=True)
else:
    print(f"JIGWELD_END 0/{args.trials} passes", flush=True)
os._exit(0)
