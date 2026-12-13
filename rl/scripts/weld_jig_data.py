#!/usr/bin/env python3
"""Labelled arm-camera pictures of the team's printed weld jig (design C), for two YOLO models (12/12).

  ./rospider rl rl/scripts/weld_jig_data.py [--n 3000] [--val 0.12] [--out data/outputs/weld/jigdata]
  needs data/assets/weld_jig/ (rl/scripts/weld_jig_mesh.py)

The robot (rospider_laser_v18: the printed laser tool on the arm) stands on a floor; joint2 is held upright
(the real robot on 12/11: its servo is out, the upper arm stands straight). The jig is put in front of it:
seam 0.25..0.65 m ahead, +-0.15 m sideways, turned +-25 deg (pass: 0.20..0.34, +-0.08, +-15), seam height H 130..300 mm (the carriage on its
columns). For each picture the arm is put (not simulated) in one of
  walk  walking pose 2 (hardware.yaml arm_walk2_pulses) with noise: what the camera sees while walking up
  view  a pose whose camera looks at the seam (rsp_arm.weld.view_pose, joint2 held)
  pass  the laser spot (laser_spot_link, 50 mm past the pointer) on the seam, as during a weld pass
and the scene is varied: grey print colour and roughness, floor colour, light, a few boxes around it.

Two label sets from the same pictures:
  <out>/          YOLO pose, class 0 `seam`: 11 points along the seam left to right (as weld_seam_data.py and
                  the irc2026 seamdet tplate_data.py: 11 points per line, YOLO pose), visibility from the rendered depth
  <out>_det/      YOLO detect, class 0 `weld_plate`: the box of the L plate (shelf + wall) cut to the
                  picture (pictures hard-linked; left out where the plate reaches behind the camera)
Not in the pictures: the real print's layer lines, the ArUco markers, lens distortion, motion blur.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=3000)
parser.add_argument("--val", type=float, default=0.12)
parser.add_argument("--out", default="data/outputs/weld/jigdata")
parser.add_argument("--seed", type=int, default=0)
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
sys.path.insert(0, str(REPO / "src/rsp_arm"))
from rsp_arm.kinematics import ARM_JOINTS, Arm  # noqa: E402
from rsp_arm.weld import view_pose  # noqa: E402

MODEL = "rospider_laser_v18"
URDF = REPO / "src/rsp_description/urdf" / f"{MODEL}.urdf"
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
JIG = json.loads((REPO / "data/assets/weld_jig/jig.json").read_text())
W, H, HFOV, NK = 640, 400, 1.288, 11
BASE_Z, FOOT_Z = 0.077, 0.11609          # base_link above the floor (r1 stance); base_footprint -> base_link
RPT = math.radians(240.0) / 1000
WALK2 = np.array([(HW["arm_walk2_pulses"][j] - 500) * RPT for j in ARM_JOINTS])
K = (W / 2 / math.tan(HFOV / 2), W / 2 / math.tan(HFOV / 2), (W - 1) / 2, (H - 1) / 2)
rng = np.random.default_rng(args.seed)
dev = "cuda:0"

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=dev))
sim_utils.GroundPlaneCfg(color=(0.6, 0.5, 0.4)).func("/World/ground", sim_utils.GroundPlaneCfg(color=(0.6, 0.5, 0.4)))
sim_utils.DomeLightCfg(intensity=1000.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=1000.0))
sim_utils.DistantLightCfg(intensity=1500.0).func("/World/sun", sim_utils.DistantLightCfg(intensity=1500.0))
_floor = sim_utils.CuboidCfg(size=(14.0, 14.0, 0.002), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.45, 0.4)))
_floor.func("/World/floor", _floor, translation=(0.0, 0.0, -0.0005))   # over the ground plane's grid, painted per picture
stage = omni.usd.get_context().get_stage()


def read_stl(path):
    data = Path(path).read_bytes()
    n = int.from_bytes(data[80:84], "little")
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3).astype(np.float64) / 1000.0          # mm -> m


def mesh_prim(path, verts):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(verts) // 3)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(verts)))))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    mat = UsdShade.Material.Define(stage, path + "_mat")
    sh = UsdShade.Shader.Define(stage, path + "_mat/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)
    x = UsdGeom.Xformable(m)
    x.AddTranslateOp()
    x.AddOrientOp()
    return sh


SH_STATIC = mesh_prim("/World/jig_static", read_stl(REPO / "data/assets/weld_jig/jig_static.stl"))
SH_MOVING = mesh_prim("/World/jig_moving", read_stl(REPO / "data/assets/weld_jig/jig_moving_H130.stl"))
N_BOX = 6
for j in range(N_BOX):
    cfg = sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.4, 0.3)))
    cfg.func(f"/World/box_{j}", cfg, translation=(5.0 + j, 5.0, -2.0))

robot = Articulation(ArticulationCfg(
    prim_path="/World/robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(REPO / "data/usd" / f"{MODEL}.usd"), activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True, enabled_self_collisions=False)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos=dict(HW["stance"])),
    actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=100.0, damping=4.0)}))


def rpy(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def rot_to_quat(R) -> tuple:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))


def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


R_OPT = rpy(-math.pi / 2, 0.0, -math.pi / 2)      # depth_cam_link -> optical frame (URDF depth_cam_joint_sim)
FOCAL = 10.0
cam = Camera(CameraCfg(
    prim_path="/World/robot/depth_cam_link/weld_cam", update_period=0.0, height=H, width=W, data_types=["rgb", "distance_to_image_plane"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=2 * FOCAL * math.tan(HFOV / 2), clipping_range=(0.02, 6.0)),
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=rot_to_quat(R_OPT), convention="ros")))
sim.reset()

names = robot.joint_names
arm_ids = [names.index(n) for n in ARM_JOINTS]
cam_id = robot.find_bodies("depth_cam_link")[0][0]
arm = Arm(URDF, tip="laser_spot_link")
cam_model = Arm(URDF, tip="depth_cam_frame")
arm.freeze(1, 0.0, pitch_tol_deg=180.0)                   # joint2 upright, as on the robot (12/11); with it held
cam_model.freeze(1, 0.0)                                   # the tool pitch follows from the position: checked below


def set_pose(path, R, t):
    x = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    ops = {op.GetOpName(): op for op in x.GetOrderedXformOps()}
    ops["xformOp:translate"].Set(Gf.Vec3d(*[float(v) for v in t]))
    q = rot_to_quat(R)
    ops["xformOp:orient"].Set(Gf.Quatf(*[float(v) for v in q]))


def set_box(j, size, pos, yaw, colour, rough):
    p = stage.GetPrimAtPath(f"/World/box_{j}")
    x = UsdGeom.Xformable(p)
    ops = {op.GetOpName(): op for op in x.GetOrderedXformOps()}
    ops["xformOp:translate"].Set(Gf.Vec3d(*[float(v) for v in pos]))
    q = rot_to_quat(rpy(0, 0, yaw))
    if "xformOp:orient" in ops:
        ops["xformOp:orient"].Set(type(ops["xformOp:orient"].Get())(*[float(v) for v in q]))
    (ops["xformOp:scale"] if "xformOp:scale" in ops else x.AddScaleOp()).Set(Gf.Vec3d(*[float(v) for v in size]))
    paint(f"/World/box_{j}", colour, rough)


def paint(root, colour, rough):
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith(root) and prim.IsA(UsdShade.Shader):
            sh = UsdShade.Shader(prim)
            if sh.GetInput("diffuseColor"):
                sh.GetInput("diffuseColor").Set(Gf.Vec3f(*[float(c) for c in colour]))
            if sh.GetInput("roughness"):
                sh.GetInput("roughness").Set(float(rough))


def shade(sh, colour, rough):
    sh.GetInput("diffuseColor").Set(Gf.Vec3f(*[float(c) for c in colour]))
    sh.GetInput("roughness").Set(float(rough))


def grey():
    g = rng.uniform(0.12, 0.55)                           # grey PLA; renders lighter than its albedo
    return np.clip(g + rng.normal(0, 0.015, 3), 0.02, 1.0)


def pose(body_id) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(robot.data.body_quat_w[0, body_id].tolist())
    T[:3, 3] = robot.data.body_pos_w[0, body_id].cpu().numpy()
    return T


def clip_segment(p0, p1):
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], p0[0]), (d[0], W - 1 - p0[0]), (-d[1], p0[1]), (d[1], H - 1 - p0[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
    return None if t0 >= t1 else (p0 + t0 * d, p0 + t1 * d)


def project(Tc, pw):
    p = Tc[:3, :3].T @ (np.asarray(pw) - Tc[:3, 3])
    return p, (np.array([K[0] * p[0] / p[2] + K[2], K[1] * p[1] / p[2] + K[3]]) if p[2] > 1e-6 else None)


out = REPO / args.out
out_det = REPO / (args.out.rstrip("/") + "_det")
for o in (out, out_det):
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (o / sub).mkdir(parents=True, exist_ok=True)
default_jp = robot.data.default_joint_pos.clone()
R0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])     # jig x -> robot -y, jig y (front -) -> +x
X0, X1 = (v / 1000 for v in JIG["seam_x"])
PT, FACE = JIG["plate_t"] / 1000, JIG["face"] / 1000
stats = {"walk": 0, "view": 0, "pass": 0, "seam": 0, "plate": 0, "det_left_out": 0, "skip": 0}
i = 0
while i < args.n:
    # ---- the jig in the robot's nominal frame (base_link at (0, 0, BASE_Z) facing +x)
    Hs = rng.uniform(0.130, 0.300)
    away = rng.random() < 0.08                              # negatives: the jig out of the way
    r = rng.random()
    kind = "walk" if (r < 0.25 or away) else "view" if r < 0.55 else "pass"
    if kind == "pass":   # joint2 held: the laser spot reaches the seam only 0.18-0.34 m ahead (12/12)
        dist, lat, yaw = rng.uniform(0.20, 0.34), rng.uniform(-0.08, 0.08), math.radians(rng.uniform(-15, 15))
    else:
        dist, lat, yaw = rng.uniform(0.25, 0.65), rng.uniform(-0.15, 0.15), math.radians(rng.uniform(-25, 25))
    Rj = rpy(0, 0, yaw) @ R0
    mid = np.array([(X0 + X1) / 2, 0.0, 0.0])
    tj = np.array([dist, lat, 0.0]) - Rj @ mid if not away else np.array([-40.0, 40.0, 0.0])
    set_pose("/World/jig_static", Rj, tj)
    set_pose("/World/jig_moving", Rj, tj + Rj @ np.array([0.0, 0.0, Hs - JIG["H0"] / 1000]))
    c_jig = grey()
    shade(SH_STATIC, c_jig if rng.random() < 0.7 else grey(), rng.uniform(0.35, 0.95))
    shade(SH_MOVING, c_jig, rng.uniform(0.35, 0.95))
    paint("/World/floor", np.clip(rng.uniform(0.15, 0.85) * np.array([1.0, rng.uniform(0.75, 1.0), rng.uniform(0.5, 1.0)])
                                   + rng.normal(0, 0.03, 3), 0.02, 1.0), rng.uniform(0.3, 1.0))
    for j in range(N_BOX):                                  # boxes around the jig, never on the seam's near side
        if rng.random() < 0.3:
            set_box(j, (0.1, 0.1, 0.1), (5.0 + j, 5.0, -2.0), 0.0, (0.5, 0.5, 0.5), 0.8)
            continue
        sz = np.array([rng.uniform(0.05, 0.6), rng.uniform(0.05, 0.6), rng.uniform(0.02, 0.45)])
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.6, 2.0)
        pos = np.array([dist + r * math.cos(ang) + 0.3, lat + r * math.sin(ang), sz[2] / 2])
        if pos[0] < 0.3 and abs(pos[1]) < 0.4:              # not on the robot
            pos[0] += 0.8
        col = (np.clip(rng.uniform(0.05, 0.9, 3), 0.02, 1.0) if rng.random() < 0.6
               else np.clip(np.array([0.62, 0.50, 0.36]) * rng.uniform(0.7, 1.2) + rng.normal(0, 0.03, 3), 0.02, 1.0))
        set_box(j, sz, pos, rng.uniform(-0.6, 0.6), col, rng.uniform(0.3, 1.0))
    stage.GetPrimAtPath("/World/dome").GetAttribute("inputs:intensity").Set(float(rng.uniform(150.0, 1300.0)))
    sun = stage.GetPrimAtPath("/World/sun")
    sun.GetAttribute("inputs:intensity").Set(float(rng.uniform(0.0, 2500.0)))
    ops = {op.GetOpName(): op for op in UsdGeom.Xformable(sun).GetOrderedXformOps()}
    if "xformOp:orient" in ops:
        q = rot_to_quat(rpy(math.radians(rng.uniform(-60, 60)), math.radians(rng.uniform(-60, 60)), 0.0))
        ops["xformOp:orient"].Set(Gf.Quatd(*q))

    # ---- the seam in the base frame
    a_b = Rj @ np.array([X0, 0.0, Hs]) + tj - np.array([0, 0, BASE_Z])
    b_b = Rj @ np.array([X1, 0.0, Hs]) + tj - np.array([0, 0, BASE_Z])
    bis = Rj @ (np.array([0.0, -1.0, 1.0]) / math.sqrt(2))                # out of the inside corner
    # ---- the robot's lean on its legs, the arm
    Rb = rpy(*(math.radians(rng.uniform(-3, 3)) for _ in range(2)), 0.0)
    qa = None
    if kind == "walk":
        qa = WALK2 + np.array([rng.normal(0, 0.12), 0.0, rng.normal(0, 0.10), rng.normal(0, 0.10), rng.uniform(-0.3, 0.3)])
    elif kind == "view":
        v = view_pose(cam_model, (a_b + b_b) / 2 + rng.normal(0, 0.03, 3), min_dist=0.25, max_miss=0.06, step=0.15)
        if v is not None:
            qa = np.array([*(v[0] + np.array([rng.normal(0, 0.10), 0.0, *rng.normal(0, 0.05, 2)])), rng.uniform(-0.3, 0.3)])
    else:
        tip = a_b + rng.uniform(0.15, 0.85) * (b_b - a_b) + rng.uniform(0.0, 0.01) * bis
        for q0 in (WALK2, np.array([0.0, 0.0, -0.6, -0.9, 0.0]), np.array([0.0, 0.0, -1.2, -0.3, 0.0]),
                   np.array([0.0, 0.0, 0.3, -1.5, 0.0])):
            q_try, ok = arm.ik(tip, 0.6, q0.copy())
            if ok and 0.0 <= arm.pose(q_try)[3] <= math.radians(80):   # the pointer aims down, not up
                qa = q_try + np.array([rng.normal(0, 0.02), 0.0, *rng.normal(0, 0.02, 2), rng.uniform(-0.3, 0.3)])
                break
    if qa is None:
        stats["skip"] += 1
        continue
    qa[1] = 0.0
    qa = np.clip(qa, arm.lower, arm.upper)
    root = robot.data.default_root_state.clone()
    pw = np.array([0.0, 0.0, BASE_Z])
    pr = pw - Rb[:, 2] * FOOT_Z
    root[0, 0:3] = torch.tensor(pr, device=dev, dtype=torch.float32)
    root[0, 3:7] = torch.tensor(rot_to_quat(Rb), device=dev, dtype=torch.float32)
    jp = default_jp.clone()
    jp[0, arm_ids] = torch.tensor(qa, dtype=torch.float32, device=dev)
    robot.write_root_pose_to_sim(root[:, :7])
    robot.write_root_velocity_to_sim(root[:, 7:])
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    robot.set_joint_position_target(jp)
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(0.005)
    sim.render()
    cam.update(0.005, force_recompute=True)
    img = np.ascontiguousarray(cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)[..., ::-1])
    depth_img = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()

    # ---- labels (world = the nominal frame here: the robot's root is placed in it)
    Tc = pose(cam_id)
    Tc[:3, :3] = Tc[:3, :3] @ R_OPT
    a_w, b_w = Rj @ np.array([X0, 0.0, Hs]) + tj, Rj @ np.array([X1, 0.0, Hs]) + tj
    seam_label = plate_label = ""
    det_ok = True
    pa, _ = project(Tc, a_w)
    pb, _ = project(Tc, b_w)
    if not away and max(pa[2], pb[2]) > 0.03:
        if pa[2] < 0.03:
            pa = pb + (pa - pb) * (pb[2] - 0.03) / (pb[2] - pa[2])
        if pb[2] < 0.03:
            pb = pa + (pb - pa) * (pa[2] - 0.03) / (pa[2] - pb[2])
        ua = np.array([K[0] * pa[0] / pa[2] + K[2], K[1] * pa[1] / pa[2] + K[3]])
        ub = np.array([K[0] * pb[0] / pb[2] + K[2], K[1] * pb[1] / pb[2] + K[3]])
        seg = clip_segment(ua, ub)
        if seg is not None and np.linalg.norm(seg[1] - seg[0]) >= 40.0:
            s0, s1 = (seg if seg[0][0] <= seg[1][0] else seg[::-1])
            kp = s0 + np.linspace(0.0, 1.0, NK)[:, None] * (s1 - s0)
            S3 = pa + np.linspace(0.0, 1.0, 200)[:, None] * (pb - pa)
            S2 = np.stack([K[0] * S3[:, 0] / S3[:, 2] + K[2], K[1] * S3[:, 1] / S3[:, 2] + K[3]], 1)
            vis = []
            for u, v_ in kp:
                zs = S3[int(np.argmin(np.linalg.norm(S2 - (u, v_), axis=1))), 2]
                zr = float(depth_img[min(H - 1, int(round(v_))), min(W - 1, int(round(u)))])
                vis.append(1 if np.isfinite(zr) and zr < zs - 0.005 else 2)
            if sum(v == 2 for v in vis) >= 3:
                lo, hi = np.maximum(kp.min(0) - 14, 0), np.minimum(kp.max(0) + 14, [W - 1, H - 1])
                c, wh = (lo + hi) / 2, hi - lo
                seam_label = (f"0 {c[0] / W:.6f} {c[1] / H:.6f} {wh[0] / W:.6f} {wh[1] / H:.6f} "
                              + " ".join(f"{u / W:.6f} {v_ / H:.6f} {vv}" for (u, v_), vv in zip(kp, vis)) + "\n")
        # the L plate's box: its 8 corners cut to the picture. With some corners behind the camera
        # the box is not a projection any more: the picture is left out of the detect set.
        box = [(x, y, z) for x in (X0, X1) for y in (-FACE, PT) for z in (Hs - PT, Hs + FACE)]
        P3 = [project(Tc, Rj @ np.array(p) + tj) for p in box]
        front = [p[0][2] > 0.03 for p in P3]
        if all(front):
            uv = np.array([p[1] for p in P3])
            lo, hi = np.maximum(uv.min(0), 0), np.minimum(uv.max(0), [W - 1, H - 1])
            if np.all(hi - lo > 12):
                c, wh = (lo + hi) / 2, hi - lo
                plate_label = f"0 {c[0] / W:.6f} {c[1] / H:.6f} {wh[0] / W:.6f} {wh[1] / H:.6f}\n"
        elif any(front):
            det_ok = False
    split = "val" if rng.random() < args.val else "train"
    f_img = out / "images" / split / f"{i:05d}.jpg"
    cv2.imwrite(str(f_img), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "labels" / split / f"{i:05d}.txt").write_text(seam_label)
    if det_ok:
        f_det = out_det / "images" / split / f"{i:05d}.jpg"
        if f_det.exists():
            f_det.unlink()
        os.link(f_img, f_det)
        (out_det / "labels" / split / f"{i:05d}.txt").write_text(plate_label)
    stats[kind] += 1
    stats["seam"] += bool(seam_label)
    stats["plate"] += bool(plate_label)
    stats["det_left_out"] += not det_ok
    if i < 16:                                             # a few with the labels drawn, for a look
        dbg = img.copy()
        if seam_label:
            for u, v_ in kp:
                cv2.circle(dbg, (int(u), int(v_)), 3, (0, 255, 0), -1)
        if plate_label:
            cv2.rectangle(dbg, (int(lo[0]), int(lo[1])), (int(hi[0]), int(hi[1])), (0, 200, 255), 2)
        cv2.imwrite(str(out / f"check_{i:02d}_{kind}.jpg"), dbg)
    i += 1
    if i % 250 == 0:
        print(f"JIGDATA {i}/{args.n} {stats}", flush=True)

(out / "data.yaml").write_text(
    f"path: /home/dev/rospider/{args.out}\ntrain: images/train\nval: images/val\nkpt_shape: [{NK}, 3]\n"
    f"flip_idx: {list(range(NK - 1, -1, -1))}\nnames:\n  0: seam\n")
(out_det / "data.yaml").write_text(
    f"path: /home/dev/rospider/{args.out.rstrip('/')}_det\ntrain: images/train\nval: images/val\nnames:\n  0: weld_plate\n")
print(f"JIGDATA_END {args.n} pictures in {out} and {out_det}: {stats}", flush=True)
os._exit(0)
