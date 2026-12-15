#!/usr/bin/env python3
"""Record one robot on the stair set, under the same conditions as eval_set.py.

rospider-rl scripts/record_stairs.py stops 2 s after the robot reaches the top and has
no heading hold, so the descent and the landing (where side exits happen) are not in
the video. This one keeps recording until the robot has crossed the set, fell, or the
time runs out, with the same command as eval_set.py --heading_hold.

  ./rospider rl rl/scripts/record_set.py --ckpt <container path> --h 0.040 \
      --out /home/dev/rospider/data/videos/name.mp4 [--view quarter|rear|side] [--seed N]

Prints one "RESULT ..." line: crossed, top, side exit, fell, largest sideways offset.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

VIEWS = {  # camera eye / look-at relative to the env origin; the set spans x = 0.4 .. 2.8 m
    "quarter": ("-0.9,-2.3,1.5", "1.4,0.0,0.0"),
    "rear": ("-1.3,0.0,1.3", "1.5,0.0,0.0"),
    "side": ("1.4,-3.0,0.9", "1.4,0.0,0.05"),
    "close": ("0.25,-0.75,0.22", "0.40,0.0,0.03"),     # side close-up of the first riser
    "front": ("0.95,-0.25,0.25", "0.35,0.0,0.03"),     # from above the first step, looking back
    "walk": ("0.2,-2.0,1.0", "1.0,0.0,0.0"),
    "around": ("0.0,-2.6,1.3", "0.0,0.0,0.0"),         # --kind flat with --vy / --wz or a backward speed           # --kind boxes / slope_up / flat: 2 m walk from the tile centre
}
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--h", type=float, default=0.040, help="riser height [m]; the real set is 0.040")
parser.add_argument("--kind", default="set", choices=["set", "boxes", "slope_up", "flat"],
                    help="boxes: random boxes, each +-h; slope_up: slope h (rise / run); crossed = 1.8 m forward")
parser.add_argument("--blind", action="store_true", help="note only; set RSP_SCAN_BLACKOUT=1 in the environment")
parser.add_argument("--secs", type=float, default=35.0)
parser.add_argument("--speed", type=float, default=0.2)
parser.add_argument("--vy", type=float, default=0.0, help="sideways command [m/s] (--kind flat, Rsp-Mixed tasks)")
parser.add_argument("--wz", type=float, default=None,
                    help="turn command [rad/s] (--kind flat, Rsp-Mixed tasks); default: heading hold")
parser.add_argument("--heading_k", type=float, default=1.0)
parser.add_argument("--no_heading_hold", action="store_true")
parser.add_argument("--view", default="quarter", choices=sorted(VIEWS))
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--out", required=True)
parser.add_argument("--task", default="Rospider-Stairs-Play-v0")
parser.add_argument("--x0", type=float, default=0.0, help="start forward offset [m] (+ = nearer the first riser)")
parser.add_argument("--back_at", type=float, default=None, help="12/14: switch to walking backward at this time [s]")
parser.add_argument("--back_v", type=float, default=0.07)
parser.add_argument("--turn_at", type=float, default=None, help="12/14: turn in place at this time [s], then forward again")
parser.add_argument("--turn_wz", type=float, default=0.3)
parser.add_argument("--turn_secs", type=float, default=3.0)
parser.add_argument("--frames", default="", help="comma-separated times [s]: also save PNG stills next to --out")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401  registers Rsp-* tasks
import isaaclab.terrains as terrain_gen  # noqa: E402
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rospider_rl.terrains import STEP_WIDTH, TERRAIN_SIZE, RospiderSetStairsCfg  # noqa: E402

TASK = args.task
WIDTH, LANDING, LAYERS = 0.60, 0.60, 4
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
if args.seed is not None:
    cfg.seed = args.seed
cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(TERRAIN_SIZE, TERRAIN_SIZE), border_width=20.0, num_rows=1, num_cols=1,
    horizontal_scale=0.05, vertical_scale=0.005, slope_threshold=0.75,
    use_cache=False, curriculum=False,
    sub_terrains={
        "set": {"set": RospiderSetStairsCfg(
            proportion=1.0, riser_range=(args.h, args.h), tread=STEP_WIDTH,
            width=WIDTH, landing=LANDING, layers=LAYERS)},
        "boxes": {"boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=1.0, grid_width=0.15, grid_height_range=(args.h, args.h), platform_width=0.6)},
        "slope_up": {"slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=1.0, slope_range=(args.h, args.h), platform_width=0.6, border_width=0.25, inverted=True)},
        "flat": {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
    }[args.kind])
cfg.scene.terrain.max_init_terrain_level = 0
cfg.curriculum.terrain_levels = None
cfg.episode_length_s = args.secs + 5.0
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
c.debug_vis = False
if hasattr(c, "free_vy"):   # Rsp-Mixed-v4: one command for every terrain kind
    c.pursuit_fraction, c.free_vy = 0.0, 0.0
    c.flat_vx, c.flat_vy, c.flat_standing = (args.speed, args.speed), (args.vy, args.vy), 0.0
    c.flat_wz = (args.wz or 0.0, args.wz or 0.0)       # flat columns have no heading hold
    c.flat_modes = None
if args.no_heading_hold:
    c.heading_command = False
    c.ranges.heading = None
    c.ranges.ang_vel_z = (0.0, 0.0)
else:
    c.heading_command = True
    c.rel_heading_envs = 1.0
    c.heading_control_stiffness = args.heading_k
    c.ranges.heading = (0.0, 0.0)
    c.ranges.ang_vel_z = (-0.5, 0.5)
cfg.events.reset_base.params["pose_range"] = {"x": (args.x0, args.x0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
# One robot: shrink the PhysX GPU buffers (sized for 2048 by default), as record_stairs.py does.
p = cfg.sim.physx
p.gpu_max_rigid_contact_count = 2 ** 18
p.gpu_max_rigid_patch_count = 2 ** 14
p.gpu_found_lost_pairs_capacity = 2 ** 14
p.gpu_found_lost_aggregate_pairs_capacity = 2 ** 16
p.gpu_total_aggregate_pairs_capacity = 2 ** 14
p.gpu_collision_stack_size = 2 ** 22
p.gpu_heap_capacity = 2 ** 22
p.gpu_temp_buffer_capacity = 2 ** 20
p.gpu_max_num_partitions = 2
cfg.viewer.resolution = (1280, 720)
cfg.viewer.origin_type = "env"
cfg.viewer.env_index = 0
eye, lookat = VIEWS[args.view]
cfg.viewer.eye = tuple(float(v) for v in eye.split(","))
cfg.viewer.lookat = tuple(float(v) for v in lookat.split(","))

env = gym.make(TASK, cfg=cfg, render_mode="rgb_array")
env_u = env.unwrapped

# The terrain is one white mesh, so the steps are hard to see on video. Overlay each
# step layer with a coloured, visual-only box (no collision), 1 mm taller than the step.
import isaaclab.sim as sim_utils  # noqa: E402

_o = env_u.scene.env_origins[0].tolist()
_total = LANDING + 2.0 * STEP_WIDTH * (LAYERS - 1)
_cx = _o[0] + (TERRAIN_SIZE - _total) * 0.25 + _total / 2
_colors = [(0.20, 0.45, 0.80), (0.95, 0.60, 0.15), (0.20, 0.65, 0.40), (0.85, 0.30, 0.30)]
for i in range(LAYERS if args.kind == "set" else 0):
    _h = (i + 1) * args.h
    _len = LANDING + 2.0 * STEP_WIDTH * (LAYERS - 1 - i)
    _box = sim_utils.CuboidCfg(
        size=(_len - 0.002 * i, WIDTH - 0.002 * i, _h + 0.001),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_colors[i % len(_colors)]))
    _box.func(f"/World/SetOverlay/layer_{i}", _box, translation=(_cx, _o[1], (_h + 0.001) / 2))

sd = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
layers = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0])
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    layers += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])
if "actor_obs_normalizer._mean" in sd:   # rsl-rl 3 EmpiricalNormalization (v1 tasks)
    mean, std = sd["actor_obs_normalizer._mean"], sd["actor_obs_normalizer._std"]

    class Norm(torch.nn.Module):
        def forward(self, x):
            return (x - mean) / (std + 1e-2)
    layers.insert(0, Norm())
policy = torch.nn.Sequential(*layers).to("cuda:0").eval()
FRAMES = sorted(float(v) for v in args.frames.split(",") if v)

robot = env_u.scene["robot"]
contact = env_u.scene.sensors["contact_forces"]
base = robot.body_names.index("base_link")
base_c = [i for i, nm in enumerate(contact.body_names) if nm == "base_link"]
obs = env.reset()[0]["policy"]
origin = env_u.scene.env_origins[0].clone()
need = LAYERS * args.h
total = LANDING + 2.0 * STEP_WIDTH * (LAYERS - 1)
x_set0 = (TERRAIN_SIZE - total) * 0.25
pos = robot.data.body_pos_w[0, base]
x0, z0 = pos[0].item(), pos[2].item()

fps = round(1.0 / env_u.step_dt)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
writer = None
peak = lat_max = 0.0
side = fell = False
side_t = fell_t = cross_t = None
end_t = None
with torch.inference_mode():
    for k in range(int(args.secs / env_u.step_dt)):
        t = k * env_u.step_dt
        CMD = env_u.command_manager.get_term("base_velocity")
        if args.back_at is not None and t >= args.back_at:
            CMD.vel_command_b[:, 0], CMD.vel_command_b[:, 1] = -args.back_v, 0.0
        if args.turn_at is not None and args.turn_at <= t < args.turn_at + args.turn_secs:
            CMD.is_heading_env[:] = False
            CMD.vel_command_b[:, :2], CMD.vel_command_b[:, 2] = 0.0, args.turn_wz
        elif args.turn_at is not None and t >= args.turn_at + args.turn_secs:
            CMD.is_heading_env[:] = not args.no_heading_hold
            CMD.vel_command_b[:, 0] = args.speed
        obs, _, term, trunc, _ = env.step(policy(obs))
        obs = obs["policy"]
        if bool(term[0] | trunc[0]):
            break  # the env has already reset the robot; do not record the restart
        pos = robot.data.body_pos_w[0, base]
        xr, lat = (pos[0] - origin[0]).item(), abs((pos[1] - origin[1]).item())
        peak = max(peak, pos[2].item() - z0)
        lat_max = max(lat_max, lat)
        if not side and lat > WIDTH / 2 and x_set0 < xr < x_set0 + total:
            side, side_t = True, t
        if not fell and contact.data.net_forces_w[0, base_c, :].norm(dim=-1).max().item() > 1.0:
            fell, fell_t = True, t
        if cross_t is None and args.kind != "set" and pos[0].item() - x0 >= 1.8:
            cross_t = t
        if cross_t is None and pos[0].item() - x0 >= 2.9 and peak >= 0.98 * need:
            cross_t = t
        frame = env.render()
        if writer is None:
            h, w = frame.shape[:2]
            writer = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out],
                stdin=subprocess.PIPE)
        writer.stdin.write(frame[..., :3].tobytes())
        if FRAMES and t >= FRAMES[0]:
            import imageio.v2 as iio  # noqa: E402
            iio.imwrite(f"{os.path.splitext(args.out)[0]}_t{FRAMES.pop(0):04.1f}.png", frame[..., :3])
        end_t = t
        if args.back_at is None and (cross_t is not None and t > cross_t + 1.5) or (fell_t is not None and t > fell_t + 2.0):
            break
writer.stdin.close()
writer.wait()
r = lambda v: "none" if v is None else f"{v:.1f}"  # noqa: E731
print(f"RESULT kind={args.kind} h_mm={args.h * 1000:.0f} seed={args.seed} view={args.view} "
      f"heading_hold={int(not args.no_heading_hold)} crossed={int(cross_t is not None)} "
      f"top={int(peak >= 0.98 * need)} side={int(side)} fell={int(fell)} "
      f"t_cross={r(cross_t)} t_side={r(side_t)} t_fell={r(fell_t)} t_end={r(end_t)} "
      f"lat_max_mm={lat_max * 1000:.0f} out={args.out}", flush=True)
os._exit(0)  # Isaac app.close() can hang
