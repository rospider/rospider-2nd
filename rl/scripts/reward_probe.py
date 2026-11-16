#!/usr/bin/env python3
"""Which reward terms pay for what on flat ground: the policy against the tripod prior alone.

Why (11/15): the v4 policies walk backward at half the commanded speed although the prior alone
walks backward at the full speed. Either the rewards prefer the slow walk (reward design), or
the policy sits at a worse point than the prior (not learned yet). This prints, per fixed
command, the mean weighted reward per second of every term for both, under the training task
(Rsp-Mixed-v4-Play, all columns flat).

  RSP_V4_MIX=0,0,0,0,1 <training env vars> ./rospider rl rl/scripts/reward_probe.py --ckpt <container path>
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", default="Rsp-Mixed-v4-Play")
parser.add_argument("--per", type=int, default=64)
parser.add_argument("--secs", type=float, default=12.0)
parser.add_argument("--scales", default="1,0", help="residual scale per variant: 1 = policy, 0 = prior alone")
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

CMDS = [("fwd 0.15", 0.15, 0.0, 0.0), ("back 0.10", -0.10, 0.0, 0.0), ("side 0.08", 0.0, 0.08, 0.0),
        ("turn 0.4", 0.0, 0.0, 0.4)]
SCALES = [float(v) for v in args.scales.split(",")]
G, P = len(CMDS) * len(SCALES), args.per
N = G * P
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=N)
cfg.episode_length_s = args.secs + 10.0
cfg.terminations.base_too_low = None
c = cfg.commands.base_velocity
c.resampling_time_range = (1e6, 1e6)
c.flat_resample_s, c.flat_standing = (1e6, 1e6), 0.0
env = gym.make(args.task, cfg=cfg)
u = env.unwrapped
dev = u.device
robot = u.scene["robot"]
term = u.command_manager.get_term("base_velocity")
assert bool(term.is_flat_env.all()), "run with RSP_V4_MIX=0,0,0,0,1"
cmd = torch.tensor([[t[1], t[2], t[3]] for t in CMDS], device=dev).repeat_interleave(P, dim=0).repeat(len(SCALES), 1)
scale = torch.tensor(SCALES, device=dev).repeat_interleave(len(CMDS) * P)[:, None]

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
rm = u.reward_manager
names = rm.active_terms
dt = u.step_dt
warm, steps = int(2.0 / dt), int((args.secs + 2.0) / dt)
acc = torch.zeros(N, len(names), device=dev)
vb = torch.zeros(N, 3, device=dev)
for k in range(steps):
    term.vel_command_b[:] = cmd
    with torch.no_grad():
        a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2)) * scale
    obs, _, _, _, _ = env.step(a)
    obs = obs["policy"]
    if k >= warm:
        acc += rm._step_reward          # weighted term value per second
        vb[:, :2] += robot.data.root_lin_vel_b[:, :2]
        vb[:, 2] += robot.data.root_ang_vel_b[:, 2]
n = steps - warm
acc, vb = acc / n, vb / n
cols = [f"{t[0]} x{s:g}" for s in SCALES for t in CMDS]
print("PROBE " + "term".ljust(24) + "".join(f"{c:>15s}" for c in cols))
m = lambda t, g: t[g * P:(g + 1) * P].mean(dim=0)  # noqa: E731
for j, name in enumerate(["vx body", "vy body", "wz body"]):
    print("PROBE " + name.ljust(24) + "".join(f"{m(vb, g)[j].item():15.3f}" for g in range(G)))
for j, name in enumerate(names):
    print("PROBE " + name.ljust(24) + "".join(f"{m(acc, g)[j].item():15.3f}" for g in range(G)))
print("PROBE " + "TOTAL".ljust(24) + "".join(f"{m(acc, g).sum().item():15.3f}" for g in range(G)))
sys.stdout.flush()
os._exit(0)
