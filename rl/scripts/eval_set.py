#!/usr/bin/env python3
"""Stair-set evaluation with side-exit metrics.

Same set, start pose, command and success rules as rospider-rl
scripts/eval_stairs.py --set (crossed = went 2.9 m forward, reached the top, never
touched the ground with the body). It adds what that script does not measure:

  ok / top   base over the second tread / on the top landing, judged by base x
             (11/09: rospider-rl judged by base height, which posture alone can raise)
  stay       still on the top landing at the end
  side       left the set sideways: base centre more than half the set width from
             the set centre line while over the set
  side_up / side_land / side_down
             the same, split by where it happened (ascent, top landing, descent)
  lat_max    largest sideways offset from the centre line [mm]
  yaw_max    largest heading error [deg]
  clean      crossed and never left the set sideways (the score to use on the real set)

--center_hold L (v1 tasks) also steers back to the centre line by pure pursuit with
lookahead L [m]: heading target = -atan(lateral offset / L), within +-0.35 rad. This needs
the lateral offset, which a blind real robot does not have; it stands for an outer loop
(operator, camera). Report both: --heading_hold is what the robot can do on its own.

--task selects the environment (default Rospider-Stairs-Play-v0; Rsp-Stairs-v1-Play for
the new model). Observation normalisation stored in the checkpoint is applied.

--heading_hold turns on heading control toward +x (along the set): the yaw-rate
command becomes k x heading error (--heading_k, default 1.0), clipped to +-0.5 rad/s. On the real robot this
corresponds to an IMU heading hold. Without it the yaw-rate command is 0, as in
eval_stairs.py, so a blind policy has nothing to correct heading drift with.

fell = the body touched the terrain (contact sensor filtered to /World/ground/terrain/mesh).
Until 2026-11-08 it was any force on base_link, which also counts self-contact: on the
new low-stance model every robot "fell" at 0.4 s when its legs pressed on the body.

Metrics stop updating for a robot after its first episode ends (fall termination),
so a robot reset to the start does not count twice.

Run through the repository wrapper:
  ./rospider rl rl/scripts/eval_set.py --ckpt <container path> [--heading_hold]
Prints one "RESULT ..." line per riser height, keys compatible with eval_stairs.py.
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--rows", type=int, default=6, help="riser heights, 10-50 mm")
parser.add_argument("--per_level", type=int, default=128)
parser.add_argument("--secs", type=float, default=35.0)
parser.add_argument("--speed", type=float, default=0.2, help="forward command [m/s]")
parser.add_argument("--heading_hold", action="store_true")
parser.add_argument("--heading_k", type=float, default=1.0)
parser.add_argument("--center_hold", type=float, default=0.0, help="pursuit lookahead [m], 0 = off")
parser.add_argument("--task", default="Rospider-Stairs-Play-v0")
parser.add_argument("--yaw0", type=float, default=0.0, help="start yaw noise +- [rad]")
parser.add_argument("--tag", default="eval")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401  registers Rospider-* tasks
import rsp_rl.tasks  # noqa: E402,F401  registers Rsp-* tasks
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rospider_rl.terrains import STEP_WIDTH, TERRAIN_SIZE, RospiderSetStairsCfg  # noqa: E402

SET_LO = float(os.environ.get("RS_SET_LO") or 0.010)
SET_HI = float(os.environ.get("RS_SET_HI") or 0.050)
WIDTH, LANDING, LAYERS = 0.60, 0.60, 4
TASK = args.task
N = args.rows * args.per_level

cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=N)
cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(TERRAIN_SIZE, TERRAIN_SIZE), border_width=20.0,
    num_rows=args.rows, num_cols=max(4, args.per_level // 16),
    horizontal_scale=0.05, vertical_scale=0.005, slope_threshold=0.75,
    use_cache=False, curriculum=True,
    sub_terrains={"set": RospiderSetStairsCfg(
        proportion=1.0, riser_range=(SET_LO, SET_HI), tread=STEP_WIDTH,
        width=WIDTH, landing=LANDING, layers=LAYERS)})
cfg.scene.terrain.max_init_terrain_level = args.rows - 1
cfg.curriculum.terrain_levels = None
cfg.episode_length_s = args.secs + 2.0
cfg.observations.policy.enable_corruption = False
cfg.events.push_robot = None
cfg.terminations.base_too_low = None
if getattr(cfg.terminations, "off_course", None) is not None:
    cfg.terminations.off_course = None   # side exits are measured below, not ended early
if hasattr(cfg.events, "actuator_gains"):
    cfg.events.actuator_gains = None
c = cfg.commands.base_velocity
c.ranges.lin_vel_x = (args.speed, args.speed)
c.ranges.lin_vel_y = (0.0, 0.0)
c.rel_standing_envs = 0.0
c.resampling_time_range = (1e4, 1e4)
if args.heading_hold:
    c.heading_command = True
    c.rel_heading_envs = 1.0
    c.heading_control_stiffness = args.heading_k
    c.ranges.heading = (0.0, 0.0)
    c.ranges.ang_vel_z = (-0.5, 0.5)
    if hasattr(c, "pursuit_fraction"):
        c.pursuit_fraction = 1.0 if args.center_hold > 0 else 0.0
        c.lookahead = args.center_hold or 0.5
elif args.center_hold > 0:
    raise SystemExit("--center_hold needs --heading_hold")
else:
    c.heading_command = False
    c.ranges.heading = None
    c.ranges.ang_vel_z = (0.0, 0.0)
cfg.events.reset_base.params["pose_range"] = {
    "x": (-0.1, 0.1), "y": (-0.06, 0.06), "yaw": (-args.yaw0, args.yaw0)}

# "fell" = the body touched the ground or a step. The plain contact sensor also reports
# self-contact (legs pressing on the body), which a low-stance model hits in normal walking.
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
cfg.scene.base_ground = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base_link", history_length=1,
                                         filter_prim_paths_expr=["/World/ground/terrain/mesh"])
env = gym.make(TASK, cfg=cfg)
env_u = env.unwrapped

# Actor MLP straight from the checkpoint (as eval_stairs.py; avoids the rsl-rl runner API).
sd = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
layers = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0])
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    layers += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])
if "actor_obs_normalizer._mean" in sd:   # rsl-rl 3 EmpiricalNormalization
    mean, std = sd["actor_obs_normalizer._mean"], sd["actor_obs_normalizer._std"]

    class Norm(torch.nn.Module):
        def forward(self, x):
            return (x - mean) / (std + 1e-2)
    layers.insert(0, Norm())
policy = torch.nn.Sequential(*layers).to("cuda:0").eval()
# RSP_EVAL_STOCH=1 adds the training action noise (checkpoint std), to tell a deterministic
# fixed point (incremental action, mean ~0, the robot freezes) from a policy that cannot walk.
ACT_STD = (sd["std"] if "std" in sd else sd["log_std"].exp()) if os.environ.get("RSP_EVAL_STOCH") else None

robot = env_u.scene["robot"]
contact = env_u.scene.sensors["contact_forces"]
terrain = env_u.scene.terrain
base = robot.body_names.index("base_link")
ground = env_u.scene.sensors["base_ground"]
base_c = [i for i, nm in enumerate(contact.body_names) if nm == "base_link"]

obs = env.reset()[0]["policy"]
level = terrain.terrain_levels.clone()
riser = SET_LO + level.float() / max(args.rows - 1, 1) * (SET_HI - SET_LO)
need = LAYERS * riser
origin = env_u.scene.env_origins.clone()
# Set geometry relative to the env origin (see rospider_rl.terrains.rospider_set_stairs).
total = LANDING + 2.0 * STEP_WIDTH * (LAYERS - 1)
x_set0 = (TERRAIN_SIZE - total) * 0.25          # start of the first step
x_land0 = x_set0 + STEP_WIDTH * (LAYERS - 1)
x_land1 = x_land0 + LANDING
x_set1 = x_set0 + total

pos = robot.data.body_pos_w[:, base]
x0, z0 = pos[:, 0].clone(), pos[:, 2].clone()
zeros = lambda: torch.zeros(N, device="cuda:0")  # noqa: E731
falses = lambda: torch.zeros(N, dtype=torch.bool, device="cuda:0")  # noqa: E731
peak, cross, lat_max, yaw_max, tilt_max = zeros(), zeros(), zeros(), zeros(), zeros()
fell, side, side_up, side_land, side_down, ended = (falses() for _ in range(6))
final = zeros()
xmax, xfin = zeros(), zeros()

steps = int(args.secs / env_u.step_dt)
with torch.inference_mode():
    for k in range(steps):
        act = policy(obs)
        if ACT_STD is not None:                 # RSP_EVAL_STOCH=1: sample like training
            act = act + ACT_STD * torch.randn_like(act)
        if os.environ.get("RSP_EVAL_ZERO"):      # RSP_EVAL_ZERO=1: v3 tripod prior alone, no policy
            act = torch.zeros_like(act)
        if os.environ.get("RSP_EVAL_DEBUG") and k < 30:
            print(f"DBA k={k} obs_abs={obs.abs().max().item():.2f} act_abs={act.abs().mean().item():.2f} "
                  f"z={robot.data.root_pos_w[:, 2].mean().item():.3f} jv={robot.data.joint_vel.abs().max().item():.2f}")
        obs, _, term, trunc, _ = env.step(act)
        obs = obs["policy"]
        live = ~ended
        pos = robot.data.body_pos_w[:, base]
        rise = pos[:, 2] - z0
        xr = pos[:, 0] - origin[:, 0]
        lat = (pos[:, 1] - origin[:, 1]).abs()
        yaw = robot.data.heading_w.abs()
        tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        hit = ground.data.force_matrix_w[:, 0, 0, :].norm(dim=-1) > 1.0
        hit_any = contact.data.net_forces_w[:, base_c, :].norm(dim=-1).max(dim=1)[0] > 1.0
        off = live & (lat > WIDTH / 2) & (xr > x_set0) & (xr < x_set1) & ~side
        side_up |= off & (xr < x_land0)
        side_land |= off & (xr >= x_land0) & (xr < x_land1)
        side_down |= off & (xr >= x_land1)
        side |= off
        upd = lambda a, b: torch.where(live, torch.maximum(a, b), a)  # noqa: E731
        peak, cross = upd(peak, rise), upd(cross, pos[:, 0] - x0)
        lat_max, yaw_max, tilt_max = upd(lat_max, lat), upd(yaw_max, yaw), upd(tilt_max, tilt)
        final = torch.where(live, rise, final)
        on_set = lat <= WIDTH / 2             # progress counts only while over the set, not beside it
        xmax = torch.where(live & on_set, torch.maximum(xmax, xr), xmax)
        xfin = torch.where(live, torch.where(on_set, xr, torch.zeros_like(xr)), xfin)
        fell |= live & hit
        if os.environ.get("RSP_EVAL_DEBUG") and k < 400 and k % 20 == 0:
            fb = contact.data.net_forces_w[:, base_c, :].norm(dim=-1).max(dim=1)[0]
            print(f"DBG k={k} hit={hit.float().mean().item():.3f} hit_any={hit_any.float().mean().item():.3f} fell={fell.float().mean().item():.3f} "
                  f"F50={fb.median().item():.2f} F90={fb.quantile(0.9).item():.2f} "
                  f"z={pos[:, 2].mean().item():.3f} xr={xr.median().item():.2f}")
        if os.environ.get("RSP_EVAL_DEBUG") and k % 50 == 0 and k <= 600:
            fp = robot.data.body_pos_w
            fi = [i for i, nm in enumerate(robot.body_names) if nm.startswith("end_")]
            print(f"DBJ k={k} jv={robot.data.joint_vel.abs().mean().item():.3f} act={act.abs().mean().item():.3f} "
                  f"cmd={env_u.command_manager.get_command('base_velocity')[0].tolist()} "
                  f"feet_x={[round((fp[:, i, 0] - origin[:, 0]).median().item(), 3) for i in fi]} "
                  f"feet_z={[round(fp[:, i, 2].median().item(), 3) for i in fi]}")
        if os.environ.get("RSP_EVAL_DEBUG") and k in (300, 1200):
            fw = contact.data.net_forces_w                       # (N, bodies, 3)
            fx = fw[..., 0].median(dim=0)[0]; fz = fw[..., 2].median(dim=0)[0]  # noqa: E702
            print(f"DBC k={k} " + " ".join(f"{nm}:{fx[i].item():+.1f}/{fz[i].item():+.1f}"
                                           for i, nm in enumerate(contact.body_names) if fw[:, i].norm(dim=-1).median() > 0.2))
            fp = robot.data.body_pos_w                            # body heights above the base origin
            print(f"DBZ k={k} " + " ".join(f"{nm}:{(fp[:, i, 0] - origin[:, 0]).median().item():.2f},{(fp[:, i, 2]).median().item():.3f}"
                                           for i, nm in enumerate(robot.body_names)))
        ended |= term | trunc
        if os.environ.get("RSP_EVAL_DEBUG") and k % 100 in (0, 1):
            q = lambda t: [round(v, 3) for v in t.quantile(torch.tensor([0.1, 0.5, 0.9], device=t.device)).tolist()]  # noqa: E731
            print(f"DBG k={k} xr={q(xr)} dy={q(pos[:, 1] - origin[:, 1])} yaw={q(robot.data.heading_w)} "
                  f"tilt={q(tilt)} z={q(rise)} ended={ended.float().mean().item():.3f}")

for lv in range(args.rows):
    m = level == lv
    if not m.any():
        continue
    f = lambda t: t[m].float().mean().item()  # noqa: E731
    # Progress is judged by where the base is on the set, not by base height: the low stance
    # can raise the base 40 mm by posture alone (11/09 v1b s1 "reached the top" of the 10 mm set
    # while kneeling 0.14 m past the first riser).
    # 11/09: base x alone also counted robots walking on the floor beside the set (56 mm: "ok"
    # 41 % with a largest tilt of 2.8 deg); xmax / xfin now only advance while over the set.
    ok = (xmax > x_set0 + STEP_WIDTH + 0.05) & ~fell          # base over the second tread
    top = (xmax > x_land0 + 0.10) & ~fell                     # base on the top landing
    full = (cross >= 2.9) & top & ~side                        # crossed without leaving the set
    stay = (xfin > x_land0) & (xfin < x_land1) & ~fell       # still on the landing at the end
    clean = full & ~side
    print(f"RESULT dir=set step_mm={f(riser) * 1000:.1f} rise_mm={f(need) * 1000:.0f} "
          f"ok={f(ok):.4f} top={f(top):.4f} full={f(full):.4f} clean={f(clean):.4f} stay={f(stay):.4f} fell={f(fell):.4f} "
          f"side={f(side):.4f} side_up={f(side_up):.4f} side_land={f(side_land):.4f} "
          f"side_down={f(side_down):.4f} lat_max_mm={f(lat_max) * 1000:.0f} "
          f"yaw_max_deg={math.degrees(f(yaw_max)):.1f} tilt_max_deg={math.degrees(f(tilt_max)):.1f} "
          f"heading_hold={int(args.heading_hold)} center_hold={args.center_hold:g} secs={args.secs:.0f}")
sys.stdout.flush()
os._exit(0)  # Isaac app.close() can hang (docs/ARCHITECTURE.md, known limitations)
