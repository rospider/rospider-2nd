#!/usr/bin/env python3
"""Labelled pictures of a fillet seam from the arm camera, made in Isaac, for a YOLO pose model.

  ./rospider rl rl/scripts/weld_seam_data.py [--n 2400] [--val 0.12] [--out data/outputs/weld/seamdata]

Same scene as sim_weld.py (robot, bench, a plate with a plate standing on it). For every picture
the scene is changed (seam length, wall height, plate depth, colours, light), the robot is put
somewhere in front of it and the arm into a pose in which the camera looks at the seam: either
drawn back as before the pass ("view") or with the tool tip near the seam as during it ("pass").
The arm is only placed, nothing is simulated.

Label (YOLO pose, one class `seam`): the true seam is projected into the picture and cut to the
picture's edges; 11 points evenly along what is left, ordered left to right, and their bounding
box. A picture with less than 40 px of seam in it gets an empty label (a negative).
This is the labelling of the user's irc2026 seamdet (N points along the line), with the true line
taken from the simulator instead of from a laser dot.

Not in the pictures: real textures, scratches, reflections, lens distortion, motion blur.
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=2400)
parser.add_argument("--val", type=float, default=0.12)
parser.add_argument("--out", default="data/outputs/weld/seamdata")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--tool", type=float, default=0.046)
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
from pxr import Gf, UsdGeom, UsdLux, UsdShade  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/rsp_arm"))
from rsp_arm.follow import seed  # noqa: E402
from rsp_arm.kinematics import ARM_JOINTS, Arm  # noqa: E402
from rsp_arm.weld import view_pose  # noqa: E402

URDF = REPO / "src/rsp_description/urdf/rospider.urdf"
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
W, H, HFOV, NK = 640, 400, 1.288, 11
BASE_Z, SX, SZ = 0.11609, 0.33, 0.11609 - 0.05
PLATE_T, WALL_T, WALL_H, PLATE_D, L0 = 0.006, 0.006, 0.06, 0.12, 0.15
K = (W / 2 / math.tan(HFOV / 2), W / 2 / math.tan(HFOV / 2), (W - 1) / 2, (H - 1) / 2)
rng = np.random.default_rng(args.seed)
dev = "cuda:0"

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=dev))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=1000.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=1000.0))
sim_utils.DistantLightCfg(intensity=1500.0).func("/World/sun", sim_utils.DistantLightCfg(intensity=1500.0))


def box(path, size, pos, colour):
    cfg = sim_utils.CuboidCfg(size=size, collision_props=sim_utils.CollisionPropertiesCfg(),
                              visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour, roughness=0.8))
    cfg.func(path, cfg, translation=pos)


bench_h = SZ - PLATE_T
box("/World/bench", (0.30, 0.50, bench_h), (SX + 0.03, 0.0, bench_h / 2), (0.25, 0.22, 0.20))
box("/World/plate", (PLATE_D, L0, PLATE_T), (SX - PLATE_D / 2 + WALL_T, 0.0, SZ - PLATE_T / 2), (0.55, 0.56, 0.58))
box("/World/wall", (WALL_T, L0, WALL_H), (SX + WALL_T / 2, 0.0, SZ + WALL_H / 2), (0.50, 0.52, 0.55))

robot = Articulation(ArticulationCfg(
    prim_path="/World/robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(REPO / "data/usd/rospider.usd"), activate_contact_sensors=False,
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
    prim_path="/World/robot/depth_cam_link/weld_cam", update_period=0.0, height=H, width=W, data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=2 * FOCAL * math.tan(HFOV / 2),
                                     clipping_range=(0.02, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=rot_to_quat(R_OPT), convention="ros")))
sim.reset()

stage = omni.usd.get_context().get_stage()
names = robot.joint_names
arm_ids = [names.index(n) for n in ARM_JOINTS]
base_id = robot.find_bodies("base_link")[0][0]
cam_id = robot.find_bodies("depth_cam_link")[0][0]
arm = Arm(URDF, tool=args.tool)
cam_model = Arm(URDF, tip="depth_cam_frame")
rod = sim_utils.CylinderCfg(radius=0.002, height=args.tool, axis="Z",
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.5, 0.1)))
rod.func("/World/robot/link5/rod", rod, translation=(0.0, 0.0, 0.08 + args.tool / 2))


def shaders(root: str):
    return [UsdShade.Shader(p) for p in stage.Traverse() if str(p.GetPath()).startswith(root) and p.IsA(UsdShade.Shader)]


def paint(root: str, colour, rough: float):
    for sh in shaders(root):
        if sh.GetInput("diffuseColor"):
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(*[float(c) for c in colour]))
        if sh.GetInput("roughness"):
            sh.GetInput("roughness").Set(float(rough))


def place(path: str, pos, scale):
    x = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    ops = {op.GetOpName(): op for op in x.GetOrderedXformOps()}
    ops["xformOp:translate"].Set(Gf.Vec3d(*[float(v) for v in pos]))
    (ops["xformOp:scale"] if "xformOp:scale" in ops else x.AddScaleOp()).Set(Gf.Vec3d(*[float(v) for v in scale]))


def metal(dark_p=0.45):
    """A plate colour: dark (mill scale, black paint) or light steel, slightly tinted."""
    g = rng.uniform(0.03, 0.22) if rng.random() < dark_p else rng.uniform(0.3, 0.85)
    return np.clip(g + rng.normal(0, 0.02, 3), 0.01, 1.0)


def pose(body_id) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(robot.data.body_quat_w[0, body_id].tolist())
    T[:3, 3] = robot.data.body_pos_w[0, body_id].cpu().numpy()
    return T


def clip_segment(p0, p1):
    """The part of the 2D segment inside the picture (Liang-Barsky), or None."""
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


out = REPO / args.out
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (out / sub).mkdir(parents=True, exist_ok=True)
default_jp = robot.data.default_joint_pos.clone()
n_pos = n_neg = 0
stats = {"view": 0, "pass": 0}
i = 0
while i < args.n:
    # ---- the scene
    L, wall_h, plate_d = rng.uniform(0.09, 0.22), rng.uniform(0.03, 0.10), rng.uniform(0.07, 0.16)
    place("/World/plate", (SX - plate_d / 2 + WALL_T, 0.0, SZ - PLATE_T / 2), (plate_d / PLATE_D, L / L0, 1.0))
    place("/World/wall", (SX + WALL_T / 2, 0.0, SZ + wall_h / 2), (1.0, L / L0, wall_h / WALL_H))
    paint("/World/plate", metal(), rng.uniform(0.3, 0.95))
    paint("/World/wall", metal(), rng.uniform(0.3, 0.95))
    paint("/World/bench", np.clip(rng.uniform(0.05, 0.8) + rng.normal(0, 0.06, 3), 0.01, 1.0), rng.uniform(0.4, 1.0))
    stage.GetPrimAtPath("/World/dome").GetAttribute("inputs:intensity").Set(float(rng.uniform(200.0, 2500.0)))
    sun = stage.GetPrimAtPath("/World/sun")
    sun.GetAttribute("inputs:intensity").Set(float(rng.uniform(0.0, 4000.0)))
    sx = UsdGeom.Xformable(sun)
    ops = {op.GetOpName(): op for op in sx.GetOrderedXformOps()}
    e = math.radians(rng.uniform(-60, 60)), math.radians(rng.uniform(-60, 60))
    q = rot_to_quat(rpy(e[0], e[1], 0.0))
    if "xformOp:orient" in ops:
        ops["xformOp:orient"].Set(Gf.Quatd(q[0], q[1], q[2], q[3]))

    # ---- the robot and the arm
    dx, dy, dyaw = rng.uniform(-0.02, 0.04), rng.uniform(-0.04, 0.04), math.radians(rng.uniform(-12, 12))
    root = robot.data.default_root_state.clone()
    root[0, 0], root[0, 1] = dx, dy
    root[0, 3:7] = torch.tensor([math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)], device=dev)
    Tb = np.eye(4)
    Tb[:3, :3] = rpy(0.0, 0.0, dyaw)
    Tb[:3, 3] = [dx, dy, BASE_Z]
    Tbw = np.linalg.inv(Tb)
    a_w, b_w = np.array([SX, L / 2, SZ]), np.array([SX, -L / 2, SZ])
    a_b, b_b = Tbw[:3, :3] @ a_w + Tbw[:3, 3], Tbw[:3, :3] @ b_w + Tbw[:3, 3]
    bis = Tbw[:3, :3] @ (np.array([-1.0, 0.0, 1.0]) / math.sqrt(2))
    side = np.cross((b_b - a_b) / np.linalg.norm(b_b - a_b), bis)
    kind = "pass" if rng.random() < 0.7 else "view"
    if kind == "pass":
        tip = a_b + rng.uniform(0.0, 1.0) * (b_b - a_b) + rng.uniform(0.001, 0.015) * bis + rng.normal(0, 0.004) * side
        qa = None
        for pitch in np.radians(rng.permutation(np.arange(30.0, 60.0, 4.0)) + rng.uniform(-2, 2)):
            q_try, ok = arm.ik(tip, pitch, seed(arm, tip, pitch))
            if ok:
                qa = q_try
                break
        if qa is None:
            continue
        qa = qa + np.array([*rng.normal(0, 0.02, 4), rng.uniform(-0.3, 0.3)])
    else:
        v = view_pose(cam_model, (a_b + b_b) / 2 + rng.normal(0, 0.02, 3), min_dist=0.30, max_miss=0.05, step=0.15)
        if v is None:
            continue
        qa = np.array([*(v[0] + np.array([rng.normal(0, 0.12), *rng.normal(0, 0.05, 3)])), rng.uniform(-0.3, 0.3)])
    qa = np.clip(qa, arm.lower, arm.upper)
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

    # ---- the label
    Tc = pose(cam_id)
    Tc[:3, :3] = Tc[:3, :3] @ R_OPT
    pa, pb = Tc[:3, :3].T @ (a_w - Tc[:3, 3]), Tc[:3, :3].T @ (b_w - Tc[:3, 3])
    label = ""
    if max(pa[2], pb[2]) > 0.03:
        if pa[2] < 0.03:
            pa = pb + (pa - pb) * (pb[2] - 0.03) / (pb[2] - pa[2])
        if pb[2] < 0.03:
            pb = pa + (pb - pa) * (pa[2] - 0.03) / (pa[2] - pb[2])
        ua = np.array([K[0] * pa[0] / pa[2] + K[2], K[1] * pa[1] / pa[2] + K[3]])
        ub = np.array([K[0] * pb[0] / pb[2] + K[2], K[1] * pb[1] / pb[2] + K[3]])
        seg = clip_segment(ua, ub)
        if seg is not None and np.linalg.norm(seg[1] - seg[0]) >= 40.0:
            s0, s1 = (seg if seg[0][0] <= seg[1][0] else seg[::-1])          # left to right
            kp = s0 + np.linspace(0.0, 1.0, NK)[:, None] * (s1 - s0)
            lo, hi = np.maximum(kp.min(0) - 14, 0), np.minimum(kp.max(0) + 14, [W - 1, H - 1])
            c, wh = (lo + hi) / 2, hi - lo
            label = (f"0 {c[0] / W:.6f} {c[1] / H:.6f} {wh[0] / W:.6f} {wh[1] / H:.6f} "
                     + " ".join(f"{u / W:.6f} {v_ / H:.6f} 2" for u, v_ in kp) + "\n")
    split = "val" if rng.random() < args.val else "train"
    cv2.imwrite(str(out / "images" / split / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "labels" / split / f"{i:05d}.txt").write_text(label)
    n_pos += bool(label)
    n_neg += not label
    stats[kind] += 1
    if i < 12 and label:                                  # a few pictures with the label drawn, for a look
        dbg = img.copy()
        for u, v_ in kp:
            cv2.circle(dbg, (int(u), int(v_)), 3, (0, 255, 0), -1)
        cv2.rectangle(dbg, (int(lo[0]), int(lo[1])), (int(hi[0]), int(hi[1])), (0, 200, 255), 1)
        cv2.imwrite(str(out / f"check_{i:02d}_{kind}.jpg"), dbg)
    i += 1
    if i % 200 == 0:
        print(f"SEAMDATA {i}/{args.n}: {n_pos} with a seam, {n_neg} without; {stats}", flush=True)

(out / "data.yaml").write_text(
    f"path: /home/dev/rospider/{args.out}\ntrain: images/train\nval: images/val\nkpt_shape: [{NK}, 3]\n"
    f"flip_idx: {list(range(NK - 1, -1, -1))}\nnames:\n  0: seam\n")
print(f"SEAMDATA_END {args.n} pictures in {out}: {n_pos} with a seam, {n_neg} without; {stats}", flush=True)
os._exit(0)
