#!/usr/bin/env python3
"""How far does a walking policy go: one terrain kind, difficulty rising over the rows.

  --kind set         the stair set, riser --lo .. --hi [m]            pass = crossed 2.9 m on the set
         boxes       random boxes 0.15 m wide, each +-h, h --lo..--hi  pass = 1.6 m forward
         noise       height noise 0..h on a 0.1 m grid, h --lo..--hi   pass = 1.6 m forward
         slope_up / slope_down   slope (rise / run) --lo..--hi         pass = 1.6 m forward
         flat                                                         pass = 1.6 m forward
A pass also needs: the body never touched the terrain, and the episode did not end early.
Command: forward --speed with a heading hold to +x (the IMU heading hold of the real robot).

For set the row value is exact. For the other kinds Isaac Lab draws the difficulty of a tile
inside its row band, so row i of n covers lo + (i .. i+1)/n x (hi - lo); the printed value is
the middle of the band.

Also printed, per row: mean forward speed, largest tilt, share of joint-time at the torque
limit (2.45 N.m, the servo's rotation torque) and the RMS joint torque. The servos give no
torque reading, so these two numbers exist only in simulation; they stand for heating.

  ./rospider rl rl/scripts/eval_terrain.py --ckpt <container path> --kind boxes --lo 0.01 --hi 0.06
Prints one "RESULT ..." line per row.
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--kind", required=True, choices=["set", "boxes", "noise", "slope_up", "slope_down", "flat"])
parser.add_argument("--lo", type=float, default=0.0)
parser.add_argument("--hi", type=float, default=0.0)
parser.add_argument("--rows", type=int, default=6)
parser.add_argument("--per_level", type=int, default=128)
parser.add_argument("--secs", type=float, default=0.0, help="default 45 for set, 25 otherwise")
parser.add_argument("--speed", type=float, default=0.15)
parser.add_argument("--task", default="Rsp-Mixed-v4-Play")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--yaw0", type=float, default=0.0, help="start heading drawn from +-yaw0 [rad]")
parser.add_argument("--y0", type=float, default=0.06, help="start sideways offset drawn from +-y0 [m]")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import isaaclab.terrains as terrain_gen  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rospider_rl.terrains import STEP_WIDTH, TERRAIN_SIZE, RospiderSetStairsCfg  # noqa: E402
from rsp_rl.tasks.walk_asset import EFFORT  # noqa: E402

K, LO, HI = args.kind, args.lo, args.hi
SECS = args.secs or (45.0 if K == "set" else 25.0)
NEED = 2.9 if K == "set" else 1.6
N = args.rows * args.per_level
WIDTH = 0.60

if K == "set":
    sub = {"set": RospiderSetStairsCfg(proportion=1.0, riser_range=(LO, HI), tread=STEP_WIDTH, width=WIDTH,
                                       landing=0.60, layers=4)}
elif K == "boxes":
    sub = {"boxes": terrain_gen.MeshRandomGridTerrainCfg(proportion=1.0, grid_width=0.15,
                                                         grid_height_range=(LO, HI), platform_width=0.6)}
elif K == "noise":
    # noise has no difficulty scaling in Isaac Lab: one sub-terrain per row, each with its own range
    sub = {f"noise{i}": terrain_gen.HfRandomUniformTerrainCfg(
        proportion=1.0, noise_range=(0.0, max(LO + (i + 0.5) / args.rows * (HI - LO), 0.005)), noise_step=0.005,
        downsampled_scale=0.1, border_width=0.25) for i in range(args.rows)}
elif K in ("slope_up", "slope_down"):
    sub = {K: terrain_gen.HfPyramidSlopedTerrainCfg(proportion=1.0, slope_range=(LO, HI), platform_width=0.6,
                                                    border_width=0.25, inverted=(K == "slope_up"))}
else:
    sub = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=N)
cfg.seed = args.seed
noise_rows = K == "noise"
cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    seed=args.seed, size=(TERRAIN_SIZE, TERRAIN_SIZE), border_width=20.0,
    num_rows=1 if noise_rows else args.rows, num_cols=args.rows if noise_rows else max(4, args.per_level // 16),
    horizontal_scale=0.05, vertical_scale=0.005, slope_threshold=0.75, use_cache=False, curriculum=True,
    sub_terrains=sub)
cfg.scene.terrain.max_init_terrain_level = 0 if noise_rows else args.rows - 1
cfg.curriculum.terrain_levels = None
cfg.episode_length_s = SECS + 2.0
cfg.observations.policy.enable_corruption = False
cfg.events.push_robot = None
cfg.terminations.base_too_low = None
if getattr(cfg.terminations, "off_course", None) is not None:
    cfg.terminations.off_course = None
if hasattr(cfg.events, "actuator_gains"):
    cfg.events.actuator_gains = None
c = cfg.commands.base_velocity
c.ranges.lin_vel_x = (args.speed, args.speed)
c.ranges.lin_vel_y = (0.0, 0.0)
c.rel_standing_envs = 0.0
c.resampling_time_range = (1e4, 1e4)
c.heading_command, c.rel_heading_envs, c.heading_control_stiffness = True, 1.0, 1.0
c.ranges.heading, c.ranges.ang_vel_z = (0.0, 0.0), (-0.5, 0.5)
c.pursuit_fraction = 0.0
if hasattr(c, "free_vy"):
    c.free_vy = 0.0
    c.flat_vx, c.flat_vy, c.flat_wz, c.flat_standing = (args.speed, args.speed), (0.0, 0.0), (0.0, 0.0), 0.0
cfg.events.reset_base.params["pose_range"] = {"x": (-0.1, 0.1), "y": (-args.y0, args.y0), "yaw": (-args.yaw0, args.yaw0)}
cfg.scene.base_ground = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base_link", history_length=1,
                                         filter_prim_paths_expr=["/World/ground/terrain/mesh"])
env = gym.make(args.task, cfg=cfg)
env_u = env.unwrapped

sd = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
layers = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0])
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    layers += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])
if "actor_obs_normalizer._mean" in sd:
    mean, std = sd["actor_obs_normalizer._mean"], sd["actor_obs_normalizer._std"]

    class Norm(torch.nn.Module):
        def forward(self, x):
            return (x - mean) / (std + 1e-2)
    layers.insert(0, Norm())
policy = torch.nn.Sequential(*layers).to("cuda:0").eval()

robot = env_u.scene["robot"]
terrain = env_u.scene.terrain
ground = env_u.scene.sensors["base_ground"]
base = robot.body_names.index("base_link")

obs = env.reset()[0]["policy"]
row = terrain.terrain_types.clone() if noise_rows else terrain.terrain_levels.clone()
origin = env_u.scene.env_origins.clone()
x0 = robot.data.body_pos_w[:, base, 0].clone()
z = lambda dtype=torch.float: torch.zeros(N, dtype=dtype, device="cuda:0")  # noqa: E731
fwd, tilt_max, lat_max, t_live, tau_sat, tau_sq = z(), z(), z(), z(), z(), z()
roll_sq, pitch_sq, rate_sq = z(), z(), z()
fell, ended, side = z(torch.bool), z(torch.bool), z(torch.bool)

steps = int(SECS / env_u.step_dt)
with torch.inference_mode():
    for k in range(steps):
        act = policy(obs)
        if os.environ.get("RSP_EVAL_ZERO"):      # tripod prior alone
            act = torch.zeros_like(act)
        obs, _, term, trunc, _ = env.step(act)
        obs = obs["policy"]
        live = ~ended
        pos = robot.data.body_pos_w[:, base]
        lat = (pos[:, 1] - origin[:, 1]).abs()
        tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        tau = robot.data.applied_torque.abs()
        fwd = torch.where(live, torch.maximum(fwd, pos[:, 0] - x0), fwd)
        tilt_max = torch.where(live, torch.maximum(tilt_max, tilt), tilt_max)
        lat_max = torch.where(live, torch.maximum(lat_max, lat), lat_max)
        t_live += live.float()
        tau_sat += live.float() * (tau >= 0.98 * EFFORT).float().mean(dim=1)
        tau_sq += live.float() * tau.square().mean(dim=1)
        g = robot.data.projected_gravity_b
        roll_sq += live.float() * torch.atan2(g[:, 1], -g[:, 2]).square()
        pitch_sq += live.float() * torch.atan2(g[:, 0], -g[:, 2]).square()
        rate_sq += live.float() * robot.data.root_ang_vel_b[:, :2].square().sum(dim=1)
        fell |= live & (ground.data.force_matrix_w[:, 0, 0, :].norm(dim=-1) > 1.0)
        if K == "set":
            side |= live & (lat > WIDTH / 2) & (fwd < NEED)
        # stop measuring once the distance is done: past it the robot walks into the next tile
        # (the next, harder row), and a fall there is not a failure of this row (fixed 11/14)
        ended |= term | trunc | (fwd >= NEED)

for i in range(args.rows):
    m = row == i
    if not m.any():
        continue
    f = lambda t: t[m].float().mean().item()  # noqa: E731
    val = LO + (i / max(args.rows - 1, 1) if K == "set" else (i + 0.5) / args.rows) * (HI - LO)
    ok = (fwd >= NEED) & ~fell & ~side
    tl = t_live.clamp(min=1.0)
    print(f"RESULT kind={K} value={val:.4f} pass={f(ok):.4f} fell={f(fell):.4f} side={f(side):.4f} "
          f"fwd_m={f(fwd):.2f} speed={f(fwd / (tl * env_u.step_dt)):.3f} "
          f"tilt_max_deg={math.degrees(f(tilt_max)):.1f} tau_sat={f(tau_sat / tl):.4f} "
          f"tau_rms={math.sqrt(f(tau_sq / tl)):.3f} roll_rms_deg={math.degrees(math.sqrt(f(roll_sq / tl))):.2f} "
          f"pitch_rms_deg={math.degrees(math.sqrt(f(pitch_sq / tl))):.2f} "
          f"rate_rms_dps={math.degrees(math.sqrt(f(rate_sq / tl))):.1f} n={int(m.sum())} secs={SECS:.0f}")
sys.stdout.flush()
os._exit(0)
