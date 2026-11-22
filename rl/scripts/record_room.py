#!/usr/bin/env python3
"""Walks one robot around a walled room (rsp_rl/tasks/room.py) with a flat policy and records
what the robot's sensors would give, with the truth, for SLAM tried offline in the ROS container.

  ./rospider rl rl/scripts/record_room.py --ckpt <container path .pt> --out <container .npz> [--laps 2]

The robot is steered along the loop of room.py by a waypoint follower that reads the TRUE pose
(the stand-in for an operator; nothing here localises). Its commands stay inside what the policy
was trained on: forward --speed [0.15 m/s], turn up to 0.5 rad/s, forward only when it faces the
waypoint. Recorded per policy tick: the joint targets sent (what the vendor joint_states carry),
the true joint angles, gyro and orientation, the gait phase, the command, one lidar turn
(ranges in the lidar frame, 450 beams, with --range_noise [0.01 m]), and the true pose.
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--task", default="Rsp-Scratch-v2")
parser.add_argument("--laps", type=float, default=2.0)
parser.add_argument("--speed", type=float, default=0.15)
parser.add_argument("--max_secs", type=float, default=600.0)
parser.add_argument("--range_noise", type=float, default=0.01)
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
from isaaclab.utils.math import quat_apply  # noqa: E402
from rsp_rl.tasks import room  # noqa: E402

play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=1)
cfg.seed = 7
cfg.episode_length_s = args.max_secs + 30.0
cfg.events.push_robot = None
for name in ("base_too_low", "base_contact", "bad_orientation"):
    if hasattr(cfg.terminations, name):
        setattr(cfg.terminations, name, None)
c = cfg.commands.base_velocity
c.resampling_time_range, c.heading_command, c.rel_standing_envs = (1e6, 1e6), False, 0.0
corner = room.apply_room(cfg)
env = gym.make(play, cfg=cfg)
u = env.unwrapped
dev = u.device
robot = u.scene["robot"]
lidar = u.scene["lidar"]
act = u.action_manager.get_term("joint_pos")
term = u.command_manager.get_term("base_velocity")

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

term.vel_command_b[:] = 0.0
obs = env.reset()[0]["policy"]
dt = u.step_dt
origin = u.scene.env_origins[0].cpu().numpy()
way = [(x + corner[0], y + corner[1]) for x, y in room.LOOP]          # relative to the env origin
targets = way[1:] + [way[0]]
targets = targets * int(math.ceil(args.laps))
targets = targets[:int(round(args.laps * len(way)))]
rng = np.random.default_rng(7)
rec = {k: [] for k in ("joint_sent", "joint_pos", "gyro_b", "quat_w", "phase", "cmd", "ranges", "pos", "yaw", "vel_b")}
wi, k, resets = 0, 0, 0
mark = (0.0, 0.0, 0.0)
while wi < len(targets) and k * dt < args.max_secs:
    d = robot.data
    p = (d.root_pos_w[0] - u.scene.env_origins[0]).cpu().numpy()
    yaw = float(d.heading_w[0])
    tx, ty = targets[wi]
    dist = math.hypot(tx - p[0], ty - p[1])
    if dist < 0.15:
        wi += 1
        continue
    err = math.atan2(ty - p[1], tx - p[0]) - yaw
    err = math.atan2(math.sin(err), math.cos(err))
    vx = args.speed * (1.0 if k * dt > 2.0 and abs(err) < 0.35 else 0.0)
    wz = float(np.clip(1.5 * err, -0.5, 0.5)) if k * dt > 2.0 else 0.0
    cmd = torch.tensor([[vx, 0.0, wz]], device=dev)
    term.vel_command_b[:] = cmd
    with torch.no_grad():
        a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2))
    o, _, term_, trunc_, _ = env.step(a)
    obs = o["policy"]
    resets += int(bool(term_[0]) or bool(trunc_[0]))
    d = robot.data
    # the ray caster's pos_w is the body it is attached to; the mounting offset is in ray_starts.
    # A range is measured from where the ray starts (11/18: measuring from pos_w put every range
    # off by up to the 0.10 m mounting offset, and SLAM failed even with the true odometry).
    start = lidar.data.pos_w[0] + quat_apply(lidar.data.quat_w[0:1], lidar.ray_starts[0, 0:1])[0]
    hits = lidar.data.ray_hits_w[0] - start
    r = hits.norm(dim=-1).cpu().numpy()
    r = np.where(np.isfinite(r) & (r < room.LIDAR_RANGE), r + rng.normal(0.0, args.range_noise, r.shape), np.inf)
    if k == 0:      # what the ray caster really does: where the rays start and how they are spaced
        dirs = lidar.ray_directions[0]
        ang = torch.atan2(dirs[:, 1], dirs[:, 0])
        rel = lidar.data.pos_w[0] - d.root_pos_w[0]
        print(f"LIDAR beams {len(dirs)}, first angles deg {[round(math.degrees(float(v)), 3) for v in ang[:3]]}, last {round(math.degrees(float(ang[-1])), 3)}, "
              f"dir z range {float(dirs[:, 2].min()):.4f}..{float(dirs[:, 2].max()):.4f}, sensor - root [m] {[round(float(v), 4) for v in rel]}, "
              f"root yaw {math.degrees(float(d.heading_w[0])):.2f}, starts {[round(float(v), 4) for v in lidar.ray_starts[0, 0]]}, "
              f"sensor quat {[round(float(v), 4) for v in lidar.data.quat_w[0]]} root quat {[round(float(v), 4) for v in d.root_quat_w[0]]}", flush=True)
    for name, v in (("joint_sent", getattr(act, "sent", act.processed_actions)[0]), ("joint_pos", d.joint_pos[0]),
                    ("gyro_b", d.root_ang_vel_b[0]), ("quat_w", d.root_quat_w[0]), ("phase", act.phase[0]),
                    ("cmd", cmd[0]), ("pos", d.root_pos_w[0] - u.scene.env_origins[0]), ("yaw", d.heading_w[0]),
                    ("vel_b", d.root_lin_vel_b[0])):
        rec[name].append(v.detach().cpu().numpy().copy())
    rec["ranges"].append(r.astype(np.float32))
    k += 1
    if k % 400 == 0:                      # 22 s without 0.3 m of progress: stuck on something
        if k and math.hypot(p[0] - mark[0], p[1] - mark[1]) < 0.3 and abs(yaw - mark[2]) < 0.3:
            print(f"STUCK at {p[0]:+.2f} {p[1]:+.2f} going to waypoint {wi}", flush=True)
            break
        mark = (p[0], p[1], yaw)
    if k % 500 == 0:
        print(f"t={k * dt:6.1f} s waypoint {wi}/{len(targets)} pos {p[0]:+.2f} {p[1]:+.2f} yaw {math.degrees(yaw):+.0f}", flush=True)
np.savez_compressed(
    args.out, dt=dt, joint_names=np.array(robot.joint_names), corner=np.array(corner), room=np.array(room.ROOM),
    boxes=np.array(room.BOXES), loop=np.array(way), lidar_pos=np.array(room.LIDAR_POS), lidar_range=room.LIDAR_RANGE,
    resets=resets, reached=wi, waypoints=len(targets), **{n: np.stack(v) for n, v in rec.items()})
print(f"RECORDED {args.out}: {k} ticks at {1 / dt:.2f} Hz ({k * dt:.0f} s), waypoints {wi}/{len(targets)}, resets {resets}")
sys.stdout.flush()
os._exit(0)
