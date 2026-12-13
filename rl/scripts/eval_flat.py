#!/usr/bin/env python3
"""Flat-ground walking of a v3 / v3V policy: speed tracking, straightness, turning, falls.

Runs the flat Play task with groups of robots, each group holding one fixed command for the
whole run (no heading control, so drift is the policy's own). After a 2 s start-up it measures
per group: forward speed along the starting heading, sideways drift and heading change per
metre walked, measured turn rate, falls (body below 40 mm or tilted over 45 deg, or an episode
end), and how large the learned residual is next to the tripod prior.

  RSP_SCAN_X0=0.42 ./rospider rl rl/scripts/eval_flat.py --ckpt <container path> \
      --task Rsp-Flat-v3V [--per 64] [--secs 15] [--zero]

--zero runs the tripod prior alone (policy output 0), for comparison. --scale k multiplies the
policy output by k, as the runner's residual_scale parameter does (12/12). One difference: here the
observed last action is the scaled one, on the robot it is the policy's own output.
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--per", type=int, default=64)
parser.add_argument("--secs", type=float, default=15.0)
parser.add_argument("--zero", action="store_true")
parser.add_argument("--scale", type=float, default=1.0, help="residual_scale: policy output times this")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--more", action="store_true", help="the direction tests (back, side, diagonal, arcs)")
parser.add_argument("--terms", action="store_true",
                    help="also print the mean reward rate of every term per command (compare with --zero)")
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
import eval_faults  # noqa: E402  (rl/scripts)

# name, vx [m/s], vy, wz [rad/s]
TESTS = [("stand", 0.0, 0.0, 0.0), ("fwd 0.10", 0.10, 0.0, 0.0), ("fwd 0.15", 0.15, 0.0, 0.0),
         ("fwd 0.22", 0.22, 0.0, 0.0), ("back 0.10", -0.10, 0.0, 0.0), ("side 0.08", 0.0, 0.08, 0.0),
         ("turn +0.4", 0.0, 0.0, 0.4), ("arc 0.15/+0.3", 0.15, 0.0, 0.3),
         ("fwd 0.15 hold", 0.15, 0.0, None), ("fwd 0.22 hold", 0.22, 0.0, None)]
if args.more:
    TESTS = [("fwd 0.15", 0.15, 0.0, 0.0), ("back 0.05", -0.05, 0.0, 0.0), ("back 0.10", -0.10, 0.0, 0.0),
             ("back 0.10 hold", -0.10, 0.0, None), ("side +0.04", 0.0, 0.04, 0.0), ("side +0.08", 0.0, 0.08, 0.0),
             ("side -0.08", 0.0, -0.08, 0.0), ("diag .10/.05", 0.10, 0.05, 0.0), ("diag -.07/.05", -0.07, 0.05, 0.0),
             ("turn +0.4", 0.0, 0.0, 0.4), ("turn -0.4", 0.0, 0.0, -0.4), ("turn +0.6", 0.0, 0.0, 0.6),
             ("arc .15/+.3", 0.15, 0.0, 0.3), ("arc .15/-.3", 0.15, 0.0, -0.3), ("arc .10/+.5", 0.10, 0.0, 0.5),
             ("arc .20/+.2", 0.20, 0.0, 0.2), ("arc -.08/+.3", -0.08, 0.0, 0.3)]
# wz None = IMU heading hold as on the stair set and on the robot: wz = clip(1.0 x heading error, +-0.5)
G, P = len(TESTS), args.per
N = G * P
play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=N)
cfg.seed = args.seed
cfg.episode_length_s = args.secs + 5.0
if not eval_faults.robust():          # RSP_EVAL_ROBUST=1: keep pushes (eval_faults.py)
    cfg.events.push_robot = None
cfg.terminations.base_too_low = None    # compares the body with the mean foot height: ends prior-only runs
                                        # whenever a tripod is lifted; falls are judged below instead
c = cfg.commands.base_velocity
c.resampling_time_range = (1e6, 1e6)
c.heading_command = False
c.rel_standing_envs = 0.0
FAULTS = eval_faults.cfg_faults(cfg) + eval_faults.cfg_legs(cfg, eval_faults.terrain_prim(cfg))
env = gym.make(play, cfg=cfg)
u = env.unwrapped
FAULTS += eval_faults.env_faults(u)
print("FAULTS", "; ".join(FAULTS) or "none", flush=True)
dev = u.device
robot = u.scene["robot"]
act = u.action_manager.get_term("joint_pos")
cmd_term = u.command_manager.get_term("base_velocity")
cmd = torch.tensor([[t[1], t[2], t[3] or 0.0] for t in TESTS], device=dev).repeat_interleave(P, dim=0)
hold = torch.tensor([t[3] is None for t in TESTS], device=dev).repeat_interleave(P)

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

cmd_term.vel_command_b[:] = cmd
obs = env.reset()[0]["policy"]
cmd_term.vel_command_b[:] = cmd
yaw_target = robot.data.heading_w.clone()
dt = u.step_dt
warm, steps = int(2.0 / dt), int((args.secs + 2.0) / dt)
fell = torch.zeros(N, dtype=torch.bool, device=dev)
res_sum = torch.zeros(N, device=dev)
pri_sum = torch.zeros(N, device=dev)
vb_sum = torch.zeros(N, 2, device=dev)    # body-frame velocity: the quantity the command and the reward are in
# 11/16: joint torque (heating; the stand row is the cost of standing) and body sway (2D lidar)
tau_sq, roll_sq, pitch_sq, rate_sq = (torch.zeros(N, device=dev) for _ in range(4))
rm = u.reward_manager
term_sum = torch.zeros(N, len(rm.active_terms), device=dev)
LEGS = eval_faults.LegStats(u)
t_meas = torch.zeros(N, device=dev)
for k in range(steps):
    err = torch.atan2(torch.sin(yaw_target - robot.data.heading_w), torch.cos(yaw_target - robot.data.heading_w))
    cmd[hold, 2] = (1.0 * err[hold]).clamp(-0.5, 0.5)
    cmd_term.vel_command_b[:] = cmd
    with torch.no_grad():
        a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2))
    if args.zero:
        a = torch.zeros_like(a)
    elif args.scale != 1.0:
        a = a * args.scale
    obs, _, term, trunc, _ = env.step(a)
    obs = obs["policy"]
    if k == warm:
        p0 = robot.data.root_pos_w[:, :2].clone()
        yaw0 = robot.data.heading_w.clone()
        yaw_prev = yaw0.clone()
        yaw_acc = torch.zeros(N, device=dev)   # summed per step: a net yaw difference wraps at 180 deg
    if k > warm:
        h = robot.data.heading_w
        yaw_acc += torch.atan2(torch.sin(h - yaw_prev), torch.cos(h - yaw_prev))
        yaw_prev = h.clone()
    if k >= warm:
        z = robot.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
        tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        fell |= (z < 0.040) | (tilt > math.radians(45)) | term
        LEGS.step(torch.ones(N, dtype=torch.bool, device=dev))
        t_meas += 1.0
        vb_sum += robot.data.root_lin_vel_b[:, :2]
        g = robot.data.projected_gravity_b
        tau_sq += robot.data.applied_torque.square().mean(dim=1)
        roll_sq += torch.atan2(g[:, 1], -g[:, 2]).square()
        pitch_sq += torch.atan2(g[:, 0], -g[:, 2]).square()
        rate_sq += robot.data.root_ang_vel_b[:, :2].square().sum(dim=1)
        term_sum += rm._step_reward    # weighted reward per second of every term at this step
        res_sum += (act.res if getattr(act, "inc", 0) > 0 else act.cfg.scale * a).abs().mean(dim=1)
        pri_sum += act.prior.abs().mean(dim=1)
T = (steps - warm - 1) * dt
d = robot.data.root_pos_w[:, :2] - p0
fwd = d[:, 0] * torch.cos(yaw0) + d[:, 1] * torch.sin(yaw0)
lat = -d[:, 0] * torch.sin(yaw0) + d[:, 1] * torch.cos(yaw0)
dyaw = yaw_acc
dist = d.norm(dim=1).clamp(min=1e-3)
print(f"{'command':14s} {'vx m/s':>7s} {'vy m/s':>7s} {'wz deg/s':>8s} {'side/m':>7s} {'yaw deg/m':>9s} "
      f"{'fell':>5s} {'residual':>8s} {'prior':>6s} {'vx body':>8s} {'vy body':>8s} {'tau rms':>8s} {'roll':>5s} {'pitch':>5s} {'rate':>6s}   ({'prior only' if args.zero else 'policy' if args.scale == 1.0 else f'policy x{args.scale:g}'}, {P} robots, {T:.0f} s)")
for g, (name, vx, vy, wz) in enumerate(TESTS):
    s = slice(g * P, (g + 1) * P)
    walked = dist[s].mean().item() > 0.2
    print(f"{name:14s} {(fwd[s] / T).mean().item():7.3f} {(lat[s] / T).mean().item():7.3f} "
          f"{math.degrees((dyaw[s] / T).mean().item()):8.1f} "
          f"{(lat[s].abs() / dist[s]).mean().item() if walked and vy == 0 and wz in (0, None) else float('nan'):7.3f} "
          f"{math.degrees((dyaw[s].abs() / dist[s]).mean().item()) if walked and not wz else float('nan'):9.1f} "
          f"{fell[s].float().mean().item():5.2f} {(res_sum[s] / (steps - warm)).mean().item():8.3f} "
          f"{(pri_sum[s] / (steps - warm)).mean().item():6.3f} "
          f"{(vb_sum[s, 0] / (steps - warm)).mean().item():8.3f} {(vb_sum[s, 1] / (steps - warm)).mean().item():8.3f} "
          f"{math.sqrt((tau_sq[s] / (steps - warm)).mean().item()):8.3f} "
          f"{math.degrees(math.sqrt((roll_sq[s] / (steps - warm)).mean().item())):5.2f} "
          f"{math.degrees(math.sqrt((pitch_sq[s] / (steps - warm)).mean().item())):5.2f} "
          f"{math.degrees(math.sqrt((rate_sq[s] / (steps - warm)).mean().item())):6.1f}")
if LEGS.on:
    for g, (name, *_r) in enumerate(TESTS):
        m = torch.zeros(N, dtype=torch.bool, device=dev)
        m[g * P:(g + 1) * P] = True
        print(f"LEGS {name:14s}" + LEGS.line(m, t_meas, dt))
    print("LEG_BODIES", LEGS.bodies())
print("vx / vy m/s = displacement along / across the STARTING heading over the run (wrong for arcs and turns: "
      "the heading changes); vx / vy body = mean velocity in the body frame, what the command asks for")
print("tau rms = RMS joint torque [N.m]; roll / pitch = RMS angle [deg]; rate = RMS roll/pitch rate [deg/s]")
print("residual / prior = mean |0.5 a| and mean |prior| per joint [rad]; side/m and yaw deg/m only for straight walking")
if args.terms:
    # 11/16: which term pays for walking slower than commanded? Run once with the policy and once
    # with --zero and compare a row: the terms where the policy's value is higher are the ones.
    names = rm.active_terms
    mean = term_sum / (steps - warm)
    print("TERMS " + " ".join(f"{n[:12]:>12s}" for n in ["command", "total"] + names))
    for g, t in enumerate(TESTS):
        m = mean[g * P:(g + 1) * P].mean(dim=0)
        print("TERMS " + f"{t[0][:12]:>12s} {m.sum().item():12.3f} " + " ".join(f"{v:12.3f}" for v in m.tolist()))
sys.stdout.flush()
os._exit(0)
