#!/usr/bin/env python3
"""Records what the leg odometry node would receive, with the true motion, for offline checks.

docs/design/v5-plan.md F1: the odometry (src/rsp_odom) must be checked against the true body
motion before anything depends on it. This runs the flat Play task with fixed commands and
writes, per policy tick and robot: joint positions, gyro and gravity in the body frame, the
gait phase, and the truth (world position, heading, body-frame velocity).

  RSP_SCAN_X0=0.42 ... ./rospider rl rl/scripts/record_odom.py --ckpt <container path> --out <container .npz>
  then: tools/eval_leg_odom.py <.npz>   (ROS container, numpy only)
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--task", default="Rsp-Flat-v3V")
parser.add_argument("--per", type=int, default=8)
parser.add_argument("--secs", type=float, default=20.0)
parser.add_argument("--zero", action="store_true", help="tripod prior alone")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TESTS = [("stand", 0.0, 0.0, 0.0), ("fwd 0.10", 0.10, 0.0, 0.0), ("fwd 0.15", 0.15, 0.0, 0.0),
         ("fwd 0.22", 0.22, 0.0, 0.0), ("back 0.10", -0.10, 0.0, 0.0), ("side +0.08", 0.0, 0.08, 0.0),
         ("side -0.08", 0.0, -0.08, 0.0), ("diag .10/.05", 0.10, 0.05, 0.0), ("turn +0.4", 0.0, 0.0, 0.4),
         ("arc .15/+.3", 0.15, 0.0, 0.3), ("arc -.08/+.3", -0.08, 0.0, 0.3)]
G, P = len(TESTS), args.per
N = G * P
play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=N)
cfg.seed = 7
cfg.episode_length_s = args.secs + 10.0
cfg.events.push_robot = None
cfg.terminations.base_too_low = None
c = cfg.commands.base_velocity
c.resampling_time_range, c.heading_command, c.rel_standing_envs = (1e6, 1e6), False, 0.0
env = gym.make(play, cfg=cfg)
u = env.unwrapped
dev = u.device
robot = u.scene["robot"]
act = u.action_manager.get_term("joint_pos")
term = u.command_manager.get_term("base_velocity")
cmd = torch.tensor([[t[1], t[2], t[3]] for t in TESTS], device=dev).repeat_interleave(P, dim=0)

sd = torch.load(args.ckpt, map_location=dev, weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
layers = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0]).to(dev)
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    layers += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])
mlp = torch.nn.Sequential(*layers).eval()
mu, sg = sd.get("actor_obs_normalizer._mean"), sd.get("actor_obs_normalizer._std")

term.vel_command_b[:] = cmd
obs = env.reset()[0]["policy"]
dt = u.step_dt
steps = int(args.secs / dt)
# 11/16: the true foot positions and contact forces too, to tell real foot slip from a wrong
# choice of stance feet (tools/foot_slip.py). The odometry itself never reads them.
sensor = u.scene["contact_forces"]
feet = [f"end_{leg}" for leg in ("RF", "RM", "RR", "LF", "LM", "LR")]
feet = [n for n in feet if n in robot.body_names] or [n for n in robot.body_names if n.startswith("end_")]
fid_r = [robot.body_names.index(n) for n in feet]
fid_s = [sensor.body_names.index(n) for n in feet]
rec = {k: [] for k in ("joint_pos", "gyro_b", "grav_b", "phase", "pos_w", "yaw", "vel_b", "foot_w", "foot_f")}
for k in range(steps):
    term.vel_command_b[:] = cmd
    with torch.no_grad():
        a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2))
    if args.zero:
        a = torch.zeros_like(a)
    obs = env.step(a)[0]["policy"]
    d = robot.data
    for name, v in (("joint_pos", d.joint_pos), ("gyro_b", d.root_ang_vel_b), ("grav_b", d.projected_gravity_b),
                    ("phase", act.phase), ("pos_w", d.root_pos_w - u.scene.env_origins), ("yaw", d.heading_w),
                    ("vel_b", d.root_lin_vel_b), ("foot_w", d.body_pos_w[:, fid_r] - u.scene.env_origins[:, None]),
                    ("foot_f", sensor.data.net_forces_w[:, fid_s].norm(dim=-1))):
        rec[name].append(v.detach().cpu().numpy().copy())
np.savez_compressed(args.out, dt=dt, joint_names=np.array(robot.joint_names), cmd=cmd.cpu().numpy(),
                    tests=np.array([t[0] for t in TESTS]), per=P, feet=np.array(feet), **{k: np.stack(v) for k, v in rec.items()})
print(f"RECORDED {args.out}: {steps} ticks at {1 / dt:.1f} Hz, {N} robots")
sys.stdout.flush()
os._exit(0)
