#!/usr/bin/env python3
"""Render robot models side by side in given joint poses (base fixed in the air), to PNG.

  ./rospider rl rl/scripts/view_models.py --out data/videos/models.png

Default: left = rospider_walk.usd in the official 70 mm stance (config/hardware.yaml),
right = the model used until 2026-11-08 (rospider_measured.usd, rospider-rl DEFAULT_POSE).
Each model stands with its feet on the ground plane at its own stance height.
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="/home/dev/rospider/data/videos/models.png")
parser.add_argument("--views", default="front,side,top")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/rospider-rl/rl/source"))
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
RSL_POSE = {  # third_party/rospider-rl/rl/source/rospider_rl/rospider_asset.py DEFAULT_POSE
    "coxa_LF_joint": +0.2455, "coxa_LM_joint": +0.0231, "coxa_LR_joint": -0.1059,
    "coxa_RF_joint": -0.2453, "coxa_RM_joint": -0.0237, "coxa_RR_joint": +0.1061,
    "femur_LF_joint": -0.4430, "femur_LM_joint": -0.2922, "femur_LR_joint": -0.3666,
    "femur_RF_joint": -0.4419, "femur_RM_joint": -0.2922, "femur_RR_joint": -0.3665,
    "tibla_LF_joint": -0.0590, "tibla_LM_joint": +0.0465, "tibla_LR_joint": -0.0353,
    "tibla_RF_joint": -0.0591, "tibla_RM_joint": +0.0464, "tibla_RR_joint": -0.0364,
}
MODELS = [  # usd, pose, base_link height above ground (feet on the ground), y offset
    ("rospider_walk", HW["stance"], 0.0773, 0.35),
    ("rospider_measured", RSL_POSE, 0.145 + 0.008, -0.35),
]

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
sim_utils.GroundPlaneCfg(color=(0.55, 0.57, 0.6)).func("/World/ground", sim_utils.GroundPlaneCfg(color=(0.55, 0.57, 0.6)))
sim_utils.DomeLightCfg(intensity=1500.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=1500.0))
sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0).func(
    "/World/sun", sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0), orientation=(0.85, 0.3, 0.35, 0.25))

robots = []
for i, (name, pose, height, y) in enumerate(MODELS):
    usd = REPO / "data/usd" / f"{name}.usd"
    cfg = ArticulationCfg(
        prim_path=f"/World/robot_{i}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, y, height), joint_pos=dict(pose)),
        actuators={"legs": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=500.0, damping=10.0)},
    )
    robots.append(Articulation(cfg))

views = {
    "front": ((1.1, 0.0, 0.35), (0.0, 0.0, 0.07)),
    "side": ((0.0, -1.3, 0.25), (0.0, 0.0, 0.07)),
    "top": ((0.6, -0.6, 0.9), (0.0, 0.0, 0.05)),
}
names = [v for v in args.views.split(",") if v in views]
cams = []
for v in names:
    cams.append(Camera(CameraCfg(
        prim_path=f"/World/cam_{v}", width=960, height=540, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 20.0)))))
sim.reset()
for cam, v in zip(cams, names):
    eye, target = views[v]
    cam.set_world_poses_from_view(torch.tensor([eye], device=sim.device), torch.tensor([target], device=sim.device))
for r in robots:
    r.write_joint_state_to_sim(r.data.default_joint_pos, torch.zeros_like(r.data.default_joint_pos))
    r.set_joint_position_target(r.data.default_joint_pos)
for _ in range(60):
    for r in robots:
        r.write_data_to_sim()
    sim.step()
    for r in robots:
        r.update(sim.get_physics_dt())
for cam in cams:
    cam.update(0.0)
for _ in range(10):
    sim.render()
images = []
for cam in cams:
    cam.update(sim.get_physics_dt())
    images.append(cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8))
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.concatenate(images, axis=0)).save(out)
for name, pose, height, y in MODELS:
    print(f"{'left' if y > 0 else 'right'}: {name} base {height * 1000:.0f} mm")
print(f"saved {out}", flush=True)
os._exit(0)
