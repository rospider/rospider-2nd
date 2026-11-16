#!/usr/bin/env python3
"""Can the simulated joint torque be trusted? (docs/design/v5-plan.md A4)

The legs use Isaac Lab's ImplicitActuator: PhysX runs the PD drive itself, and
`applied_torque` is Isaac Lab's own estimate of it, computed from the state before the physics
step. The torque reward (walk_v5) and the heating numbers of the evaluations (tau_rms, tau_sat)
read that estimate. This compares it, on flat ground with fixed commands, with
  pd     clip(kp (target - q) - kd qd, +-2.45), from the state after the step
  phys   the joint force PhysX reports (get_dof_projected_joint_forces), if available
and prints the RMS of each and of the differences.

  RSP_SCAN_X0=0.42 ... ./rospider rl rl/scripts/check_torque.py --ckpt <container path>
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", default="Rsp-Flat-v3V")
parser.add_argument("--per", type=int, default=32)
parser.add_argument("--secs", type=float, default=10.0)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsp_rl.tasks.walk_asset import EFFORT  # noqa: E402

TESTS = [("stand", 0.0, 0.0, 0.0), ("fwd 0.15", 0.15, 0.0, 0.0), ("back 0.10", -0.10, 0.0, 0.0),
         ("side 0.08", 0.0, 0.08, 0.0), ("turn 0.4", 0.0, 0.0, 0.4)]
G, P = len(TESTS), args.per
N = G * P
play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=N)
cfg.seed = 7
cfg.episode_length_s = args.secs + 5.0
cfg.events.push_robot = None
cfg.terminations.base_too_low = None
c = cfg.commands.base_velocity
c.resampling_time_range, c.heading_command, c.rel_standing_envs = (1e6, 1e6), False, 0.0
env = gym.make(play, cfg=cfg)
u = env.unwrapped
dev = u.device
robot = u.scene["robot"]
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
warm, steps = int(2.0 / dt), int((args.secs + 2.0) / dt)
keys = ("est", "pd", "phys", "est-pd", "est-phys")
acc = {k: torch.zeros(N, device=dev) for k in keys}
have_phys = True
for k in range(steps):
    term.vel_command_b[:] = cmd
    with torch.no_grad():
        a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2))
    obs = env.step(a)[0]["policy"]
    if k < warm:
        continue
    d = robot.data
    est = d.applied_torque
    pd = (d.joint_stiffness * (d.joint_pos_target - d.joint_pos) - d.joint_damping * d.joint_vel).clamp(-EFFORT, EFFORT)
    try:
        phys = robot.root_physx_view.get_dof_projected_joint_forces()
    except Exception as e:  # noqa: BLE001
        if have_phys:
            print("CHECK phys not available:", e)
        have_phys, phys = False, torch.zeros_like(est)
    for name, v in (("est", est), ("pd", pd), ("phys", phys), ("est-pd", est - pd), ("est-phys", est - phys)):
        acc[name] += v.square().mean(dim=1)
n = steps - warm
print("CHECK kp", robot.data.joint_stiffness[0, :3].tolist(), "kd", robot.data.joint_damping[0, :3].tolist())
print("CHECK " + "command".ljust(12) + "".join(f"{k:>10s}" for k in keys) + "   RMS over joints and time [N.m]")
for g, t in enumerate(TESTS):
    s = slice(g * P, (g + 1) * P)
    print("CHECK " + t[0].ljust(12) + "".join(f"{math.sqrt((acc[k][s] / n).mean().item()):10.3f}" for k in keys))
sys.stdout.flush()
os._exit(0)
