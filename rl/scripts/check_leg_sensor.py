#!/usr/bin/env python3
"""Positive control for eval_faults.py RSP_EVAL_LEGS (12/05): does the leg-leg contact sensor see legs that DO touch?

  RSP_EVAL_LEGS=1 ./rospider rl rl/scripts/check_leg_sensor.py

Four robots of the flat task, held in the air-free stance on the ground; the front and middle left coxa joints are
driven toward each other (robot 0: LF -1.2 / LM +1.2 rad, robot 1: the other way, robots 2-3 stay in the stance).
Prints the sensor's shape and the largest leg-leg force per robot. Expected: 0 and 1 (or one of them) well over 2 N, 2-3 under 2 N.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Rsp-ScratchFlatV-v1-Play")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import eval_faults  # noqa: E402

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=4)
cfg.events.push_robot = None
print("FAULTS", eval_faults.cfg_legs(cfg, eval_faults.terrain_prim(cfg)), flush=True)
env = gym.make(args.task, cfg=cfg)
u = env.unwrapped
env.reset()
robot = u.scene["robot"]
s = u.scene.sensors["leg_self"]
names = robot.joint_names
q = robot.data.default_joint_pos.clone()
lf, lm = names.index("coxa_LF_joint"), names.index("coxa_LM_joint")
q[0, lf], q[0, lm] = -1.2, 1.2
q[1, lf], q[1, lm] = 1.2, -1.2
peak = torch.zeros(4, device=u.device)
net = torch.zeros(4, 18, device=u.device)
for k in range(300):
    robot.set_joint_position_target(q)
    robot.write_data_to_sim()
    u.sim.step(render=False)
    robot.update(u.physics_dt)
    s.update(u.physics_dt, force_recompute=True)
    f = (s.data.net_forces_w - u.scene.sensors["leg_terrain"].data.force_matrix_w[:, :, 0, :]).norm(dim=-1).max(dim=1).values   # as LegStats
    if k >= 100:                                  # after the drop onto the floor
        peak = torch.maximum(peak, f)
    if k in (5, 50, 150, 299):
        ff = (s.data.net_forces_w - u.scene.sensors["leg_terrain"].data.force_matrix_w[:, :, 0, :]).norm(dim=-1)
        print("STEP", k, [[(s.body_names[j], round(float(ff[i, j]), 1)) for j in range(18) if ff[i, j] > 1.0] for i in (2, 3)], flush=True)
    net = torch.maximum(net, s.data.net_forces_w.norm(dim=-1))
print("SENSOR bodies", s.body_names, flush=True)
print("JOINTS after", [[round(float(robot.data.joint_pos[i, j]), 2) for j in (lf, lm)] for i in range(4)], flush=True)
print("NET peak unfiltered force per body, robots 0-1:", [[(s.body_names[j], round(float(net[i, j]), 1)) for j in range(18) if net[i, j] > 0.5] for i in range(2)], flush=True)
print("PEAK leg-leg force per robot [N]", [round(float(v), 2) for v in peak], flush=True)
import omni.usd  # noqa: E402
from pxr import UsdPhysics  # noqa: E402
st = omni.usd.get_context().get_stage()
print("TERRAIN", u.cfg.scene.terrain.terrain_type, [str(p.GetPath()) for p in st.Traverse()
      if str(p.GetPath()).startswith("/World/ground") and p.HasAPI(UsdPhysics.CollisionAPI)][:5], flush=True)
import os  # noqa: E402
os._exit(0)
