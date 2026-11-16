#!/usr/bin/env python3
"""Can the model climb the stair set at all? A scripted tripod gait, no policy.

Every v1 policy stopped at the first riser (docs/experiments/2026-11-08-stairs-training.md,
6.2-6.5). Before more reward changes, this checks the model itself: joint ranges, foot
reach, collisions, torque. It drives absolute joint targets (not the incremental action)
with a plain open-loop tripod gait: the swing tripod lifts the femur and swings the coxa
forward, the stance tripod sweeps the coxa back.

Joint sign conventions are measured first, not assumed: with the robot standing, one leg
at a time lifts its femur / turns its coxa and the foot movement is read back.

  RSP_MODEL=rospider_walk ./rospider rl rl/scripts/gait_probe.py \
      [--risers 0.010,0.026,0.040] [--secs 30] [--period 1.0] [--swing 0.30] [--lift 0.6]

Prints the measured signs, then per riser the base x / height over time, and "RESULT"
lines: furthest base x, whether the base reached the second tread / the top landing.
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--risers", default="0.010,0.026,0.040")
parser.add_argument("--secs", type=float, default=30.0)
parser.add_argument("--period", type=float, default=1.0)
parser.add_argument("--swing", type=float, default=0.30, help="coxa swing amplitude +- [rad]")
parser.add_argument("--lift", type=float, default=0.6, help="femur lift at mid-swing [rad]")
parser.add_argument("--tuck", type=float, default=0.0, help="tibia change at mid-swing [rad], sign as measured")
parser.add_argument("--task", default="Rsp-Stairs-v1-Play")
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
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rospider_rl.terrains import STEP_WIDTH, TERRAIN_SIZE  # noqa: E402
from rospider_rl.terrains import RospiderSetStairsCfg  # noqa: E402

RISERS = [float(v) for v in args.risers.split(",")]
N = len(RISERS)
LAYERS, LANDING, WIDTH = 4, 0.60, 0.60
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=N)
cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(TERRAIN_SIZE, TERRAIN_SIZE), border_width=20.0, num_rows=N, num_cols=1,
    horizontal_scale=0.05, vertical_scale=0.005, slope_threshold=0.75, use_cache=False, curriculum=True,
    sub_terrains={"set": RospiderSetStairsCfg(proportion=1.0, riser_range=(min(RISERS), max(RISERS)),
                                              tread=STEP_WIDTH, width=WIDTH, landing=LANDING, layers=LAYERS)})
cfg.scene.terrain.max_init_terrain_level = N - 1
cfg.curriculum.terrain_levels = None
cfg.episode_length_s = args.secs + 20.0
cfg.terminations.base_too_low = None
cfg.terminations.base_tilted = None
for name in ("off_course",):
    if getattr(cfg.terminations, name, None) is not None:
        setattr(cfg.terminations, name, None)
for name in ("push_robot", "actuator_gains", "base_external_force_torque"):
    if getattr(cfg.events, name, None) is not None:
        setattr(cfg.events, name, None)
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)   # offset mode
env = gym.make(args.task, cfg=cfg)
u = env.unwrapped
env.reset()

robot = u.scene["robot"]
sim, dt = u.sim, u.physics_dt
origin = u.scene.env_origins
terrain = u.scene.terrain
levels = terrain.terrain_levels.clone()
riser_of = [min(RISERS) + lv.item() / max(N - 1, 1) * (max(RISERS) - min(RISERS)) for lv in levels]
jn, bn = robot.joint_names, robot.body_names
J = {n: i for i, n in enumerate(jn)}
B = {n: i for i, n in enumerate(bn)}
LEGS = ["LF", "LM", "LR", "RF", "RM", "RR"]
TRIPOD_A = {"LF", "RM", "LR"}
q0 = robot.data.default_joint_pos.clone()
total = LANDING + 2.0 * STEP_WIDTH * (LAYERS - 1)
x_set0 = (TERRAIN_SIZE - total) * 0.25
x_land0 = x_set0 + STEP_WIDTH * (LAYERS - 1)


def run(target, secs):
    for _ in range(int(secs / dt)):
        robot.set_joint_position_target(target)
        u.scene.write_data_to_sim()
        sim.step(render=False)
        u.scene.update(dt)


def foot(leg):
    p = robot.data.body_pos_w[0, B[f"end_{leg}"]]
    return p[0].item(), p[2].item()


# ---- 1. stand, then measure signs on env 0 -----------------------------------------------------
run(q0, 1.5)
sign = {}
for leg in ("LM", "RM"):
    for part, delta in (("femur", 0.4), ("coxa", 0.3), ("tibla", 0.4)):
        base_t = q0.clone()
        if part != "femur":    # read coxa / tibia with the foot lifted off the ground
            base_t[:, J[f"femur_{leg}_joint"]] += 0.4 * sign[("femur", leg)]
            run(base_t, 0.4)
        x0, z0 = foot(leg)
        t = base_t.clone()
        t[:, J[f"{part}_{leg}_joint"]] += delta
        run(t, 0.4)
        x1, z1 = foot(leg)
        if part == "femur":
            sign[(part, leg)] = 1.0 if z1 > z0 else -1.0        # + lifts the foot
        elif part == "coxa":
            sign[(part, leg)] = 1.0 if x1 > x0 else -1.0        # + moves the foot forward
        else:
            sign[(part, leg)] = 1.0 if x1 > x0 else -1.0        # + extends the foot forward/out
        print(f"SIGN {part}_{leg}: delta {delta:+.1f} -> foot dx {(x1 - x0) * 1000:+.0f} mm dz {(z1 - z0) * 1000:+.0f} mm"
              f" => {'+' if sign[(part, leg)] > 0 else '-'}", flush=True)
        run(q0, 0.6)
side = {leg: leg[0] for leg in LEGS}


def s(part, leg):
    return sign[(part, ("LM" if side[leg] == "L" else "RM"))]


# ---- 2. scripted tripod gait on every env ---------------------------------------------------------
env.reset()
run(q0, 1.5)
base = B["base_link"]
start_x = (robot.data.body_pos_w[:, base, 0] - origin[:, 0]).clone()
z_start = robot.data.body_pos_w[:, base, 2].clone()
xmax = start_x.clone()
T = args.period
steps = int(args.secs / dt)
for k in range(steps):
    t = k * dt
    ph = (t / T) % 1.0
    target = q0.clone()
    for leg in LEGS:
        p = ph if leg in TRIPOD_A else (ph + 0.5) % 1.0
        if p < 0.5:      # swing: coxa back -> front, femur lifted (sin profile)
            c = -1.0 + 4.0 * p
            lift = math.sin(2.0 * math.pi * p)
        else:            # stance: coxa front -> back
            c = 1.0 - 4.0 * (p - 0.5)
            lift = 0.0
        target[:, J[f"coxa_{leg}_joint"]] += s("coxa", leg) * args.swing * c
        target[:, J[f"femur_{leg}_joint"]] += s("femur", leg) * args.lift * lift
        target[:, J[f"tibla_{leg}_joint"]] += s("tibla", leg) * args.tuck * lift
    robot.set_joint_position_target(target)
    u.scene.write_data_to_sim()
    sim.step(render=False)
    u.scene.update(dt)
    xr = robot.data.body_pos_w[:, base, 0] - origin[:, 0]
    xmax = torch.maximum(xmax, xr)
    if k % int(2.0 / dt) == 0:
        z = robot.data.body_pos_w[:, base, 2] - z_start
        tq = robot.data.applied_torque.abs().max().item()
        print(f"T t={t:4.1f} " + " ".join(f"[{riser_of[i] * 1000:.0f}mm x={xr[i].item():.2f} dz={z[i].item() * 1000:+.0f}]"
                                          for i in range(N)) + f" tau_max={tq:.2f}", flush=True)

for i in range(N):
    print(f"RESULT riser_mm={riser_of[i] * 1000:.0f} xmax={xmax[i].item():.2f} "
          f"second_tread={int(xmax[i].item() > x_set0 + STEP_WIDTH + 0.05)} top={int(xmax[i].item() > x_land0 + 0.10)} "
          f"period={T} swing={args.swing} lift={args.lift} tuck={args.tuck}", flush=True)
sys.stdout.flush()
os._exit(0)
