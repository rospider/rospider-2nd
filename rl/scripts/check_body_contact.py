#!/usr/bin/env python3
"""Does the training body-contact term (walk_v3.py _apply_body_contact) see what eval_set.py
counts as "fell"? Runs the Play task with a few robots and a trained policy and prints, per
second, the share of robots whose body touches the terrain according to the training sensor
(body_ground) and the share with a non-zero body_contact reward.

  RSP_BODY_W=-2 RS_SET_LO=0.056 RS_SET_HI=0.056 ./rospider rl rl/scripts/check_body_contact.py \
      --ckpt <container path> --task Rsp-Stairs-v3 [--envs 8] [--secs 20]
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--envs", type=int, default=8)
parser.add_argument("--secs", type=float, default=20.0)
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

play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=args.envs)
assert hasattr(cfg.rewards, "body_contact"), "set RSP_BODY_W (non-zero) so the term exists"
env = gym.make(play, cfg=cfg)
u = env.unwrapped
sd = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
layers = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0]).to("cuda:0")
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    layers += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])
mlp = torch.nn.Sequential(*layers).eval()
mu, sg = sd.get("actor_obs_normalizer._mean"), sd.get("actor_obs_normalizer._std")
rm = u.reward_manager
idx = rm.active_terms.index("body_contact")
sensor = u.scene.sensors["body_ground"]
plain = u.scene.sensors["contact_forces"]
robot = u.scene["robot"]
base_c = plain.find_bodies("base_link")[0]
x0 = robot.data.root_pos_w[:, 0].clone()
obs = env.reset()[0]["policy"]
steps_per_s = round(1.0 / u.step_dt)
touch_s = rew_s = 0.0
ever = torch.zeros(args.envs, dtype=torch.bool, device="cuda:0")
for k in range(int(args.secs * steps_per_s)):
    x = obs if mu is None else (obs - mu) / (sg + 1e-2)
    with torch.no_grad():
        a = mlp(x)
    obs = env.step(a)[0]["policy"]
    f = sensor.data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2))
    touch = f > 0.5
    ever |= touch
    touch_s += touch.float().mean().item()
    rew_s += (rm._step_reward[:, idx] != 0).float().mean().item()
    if (k + 1) % steps_per_s == 0:
        print(f"t={(k + 1) / steps_per_s:4.0f}s  touching {touch_s / steps_per_s:.2f}  "
              f"reward!=0 {rew_s / steps_per_s:.2f}  max force {f.max().item():.1f} N  plain base {plain.data.net_forces_w[:, base_c].norm(dim=-1).max().item():.1f} N  dx {(robot.data.root_pos_w[:, 0] - x0).mean().item():.2f} m  z {robot.data.root_pos_w[:, 2].mean().item():.3f}  cmd {u.command_manager.get_command('base_velocity')[0].tolist()}  ever {ever.float().mean().item():.2f}")
        touch_s = rew_s = 0.0
print(f"RESULT ever_touched={ever.float().mean().item():.3f}")
sys.stdout.flush()
os._exit(0)
