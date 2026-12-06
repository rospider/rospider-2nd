#!/usr/bin/env python3
"""How much of the arm camera's picture the end effector hides, rendered in Isaac (12/05).

  ./rospider rl rl/scripts/check_tool_camera.py [--model rospider_laser_v14] [--name v14]

User (12/05): with the printed v14 assembled on the URDF, check that it does not block the camera.
The robot (USD from the URDF, body fixed in the air) in an empty world; the arm camera (depth_cam_frame,
640 x 400, 73.8 deg across, as sim_weld.py) renders depth twice in each pose: with the tool and with the
tool's bodies (gripper_link, r_link and any finger links) made invisible. A pixel is hidden by the tool
where the first depth is nearer than the second by more than 1 mm. Everything else of the robot (arm
links in view) stays in both pictures and is not counted.
Poses: the walking pose (hardware.yaml arm_walk_pulses), the weld view pose (rsp_arm.weld.view_pose for
the sim_weld seam), and the walking pose with joint5 (wrist roll) turned -2.0..+2.0 rad.
For the laser model also: is laser_spot_link (50 mm beyond the pointer's front) inside the picture and in
front of the tool, i.e. could the camera see the spot.
Output: data/outputs/tool_camera/<name>.json, <name>_<pose>.png (picture with the hidden pixels red).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="rospider_laser_v14", help="URDF/USD name (data/usd/<model>.usd)")
parser.add_argument("--name", default=None)
parser.add_argument("--seam_x", type=float, default=0.36)
parser.add_argument("--seam_z", type=float, default=-0.05)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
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
from rsp_arm.weld import view_pose  # noqa: E402

NAME = args.name or args.model
URDF = REPO / "src/rsp_description/urdf" / f"{args.model}.urdf"
USD = REPO / "data/usd" / f"{args.model}.usd"
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
W, H, HFOV = 640, 400, 1.288
PULSE = math.radians(0.24)
OUT = REPO / "data/outputs/tool_camera"
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda:0"
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=dev))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=1500.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=1500.0))

robot = Articulation(ArticulationCfg(
    prim_path="/World/robot",
    spawn=sim_utils.UsdFileCfg(usd_path=str(USD), activate_contact_sensors=False,
                               rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                               articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                                   fix_root_link=True, enabled_self_collisions=False)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5), joint_pos=dict(HW["stance"])),
    actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=200.0, damping=5.0)}))


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def rot_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))


FOCAL = 10.0
R_OPT = rpy(-math.pi / 2, 0.0, -math.pi / 2)
cam = Camera(CameraCfg(
    prim_path="/World/robot/depth_cam_link/check_cam", update_period=0.0, height=H, width=W,
    data_types=["distance_to_image_plane", "rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=2 * FOCAL * math.tan(HFOV / 2),
                                     clipping_range=(0.01, 5.0)),
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=rot_to_quat(R_OPT), convention="ros")))
sim.reset()

import cv2  # noqa: E402
import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402

stage = omni.usd.get_context().get_stage()
names = robot.joint_names
arm_ids = [names.index(n) for n in ARM_JOINTS]
TOOL_BODIES = [b for b in robot.body_names if b in ("gripper_link", "r_link", "l_link", "l_in_link", "l_out_link",
                                                     "r_in_link", "r_out_link")]
tool_prims = []
for p in stage.Traverse():
    s = str(p.GetPath())
    if s.startswith("/World/robot/") and s.rsplit("/", 1)[-1] in TOOL_BODIES and p.IsA(UsdGeom.Imageable):
        tool_prims.append(p)
print("TOOL bodies", TOOL_BODIES, "prims", [str(p.GetPath()) for p in tool_prims], flush=True)
cam_id = robot.find_bodies("depth_cam_link")[0][0]
spot_id = robot.find_bodies("laser_spot_link")[0][0] if "laser_spot_link" in robot.body_names else None
K = (W / 2 / math.tan(HFOV / 2), W / 2 / math.tan(HFOV / 2), (W - 1) / 2, (H - 1) / 2)
if "r_joint" in names and args.model.startswith("rospider_laser"):
    robot.data.default_joint_pos[0, names.index("r_joint")] = 0.25        # ON: the jaw up, the laser on


def quat_to_rot(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def set_arm(q_arm):
    jp = robot.data.default_joint_pos.clone()
    jp[0, arm_ids] = torch.tensor(q_arm, dtype=torch.float32, device=dev)
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    robot.set_joint_position_target(jp)
    robot.write_data_to_sim()
    for _ in range(4):
        sim.step(render=False)
        robot.update(0.005)
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    sim.step(render=False)
    robot.update(0.005)


def render(visible: bool):
    for p in tool_prims:
        im = UsdGeom.Imageable(p)
        im.MakeVisible() if visible else im.MakeInvisible()
    for _ in range(3):                      # let the renderer catch up with the visibility change
        sim.render()
    cam.update(0.005, force_recompute=True)
    d = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy().astype(float)
    rgb = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
    d[~np.isfinite(d)] = np.inf
    return d, rgb


walk = np.array([(HW["arm_walk_pulses"][j] - 500) * PULSE for j in ARM_JOINTS])
cam_model = Arm(URDF, tip="depth_cam_frame")
view = view_pose(cam_model, np.array([args.seam_x, 0.0, args.seam_z]))
poses = {"walk": walk}
if view is not None:
    poses["weld_view"] = np.array([*view[0], 0.0])
for r in (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0):
    q = walk.copy()
    q[4] = r
    poses[f"walk_roll{r:+.1f}"] = q

res = {"model": args.model, "tool_bodies": TOOL_BODIES, "picture": [W, H, round(math.degrees(HFOV), 1)], "poses": {}}
for name, q in poses.items():
    set_arm(q)
    d_tool, rgb = render(True)
    d_none, _ = render(False)
    hid = d_tool < d_none - 0.001
    row = {"q": np.round(q, 3).tolist(), "hidden_pct": round(float(hid.mean() * 100), 2)}
    if hid.any():
        ys, xs = np.nonzero(hid)
        row["hidden_rows"] = [int(ys.min()), int(ys.max())]
        row["hidden_bottom_band_pct"] = round(float(hid[int(H * 0.8):].mean() * 100), 1)
        row["hidden_centre_pct"] = round(float(hid[H // 4: 3 * H // 4, W // 4: 3 * W // 4].mean() * 100), 2)
        row["tool_nearest_m"] = round(float(d_tool[hid].min()), 3)
    if spot_id is not None:
        Tc = np.eye(4)
        Tc[:3, :3] = quat_to_rot(robot.data.body_quat_w[0, cam_id].tolist()) @ R_OPT
        Tc[:3, 3] = robot.data.body_pos_w[0, cam_id].cpu().numpy()
        sp = robot.data.body_pos_w[0, spot_id].cpu().numpy()
        pc = Tc[:3, :3].T @ (sp - Tc[:3, 3])
        u, v = K[0] * pc[0] / pc[2] + K[2], K[1] * pc[1] / pc[2] + K[3]
        inside = pc[2] > 0 and 0 <= u < W and 0 <= v < H
        row["spot_px"] = [round(float(u), 1), round(float(v), 1)]
        row["spot_range_m"] = round(float(pc[2]), 3)
        row["spot_in_picture"] = bool(inside)
        if inside:
            # in front of everything of the tool along that ray (the tool's depth at the pixel, around it 3 px)
            ui, vi = int(round(u)), int(round(v))
            win = d_tool[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
            row["spot_seen"] = bool((win >= pc[2] - 0.002).all())
    res["poses"][name] = row
    print("CAM", name, json.dumps(row), flush=True)
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    img[hid] = (0.4 * img[hid] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    if spot_id is not None and row.get("spot_in_picture"):
        cv2.circle(img, (int(round(row["spot_px"][0])), int(round(row["spot_px"][1]))), 6, (0, 255, 0), 2)
    cv2.putText(img, f"{name}: tool hides {row['hidden_pct']:.1f} %", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(OUT / f"{NAME}_{name}.png"), img)
(OUT / f"{NAME}.json").write_text(json.dumps(res, indent=1))
print("CAM_END", NAME, {k: v["hidden_pct"] for k, v in res["poses"].items()}, flush=True)
os._exit(0)
