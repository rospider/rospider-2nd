#!/usr/bin/env python3
"""Record one robot on one varied flight of stairs (flight_terrain.py), under the conditions of
eval_terrain.py --kind flight_up: up the near side, across the landing, down the far side.

  RSP_... ./rospider rl rl/scripts/record_flight.py --ckpt <container path> --riser 0.15 --variant 3 \
      --out /home/dev/rospider/data/videos/name.mp4 [--view side|quarter|rear] [--speed 0.08] [--yaw0 0.0]

The environment assignments (servo conditions, RSP_CLOCK_HZ, RSP_SCAN_BLACKOUT, ...) are the ones
of the evaluation; this script does not set them. The video is in real time.
Prints one "RESULT ..." line: top reached, far side reached, body touched (time), ended how.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--riser", type=float, default=0.15, help="nominal riser [m]; each step is +-10 %")
parser.add_argument("--variant", type=int, default=0)
parser.add_argument("--secs", type=float, default=75.0)
parser.add_argument("--speed", type=float, default=0.08)
parser.add_argument("--yaw0", type=float, default=0.0, help="start heading [rad]")
parser.add_argument("--view", default="side", choices=["side", "quarter", "rear", "close"])
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", required=True)
parser.add_argument("--task", default="Rsp-ScratchHouse-v1-Play")
parser.add_argument("--frames", default="", help="comma-separated times [s]: also save PNG stills next to --out")
parser.add_argument("--overlap", action="store_true",
                    help="measure how deep the links' meshes go into the steps (prints OVERLAP lines)")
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
import rsp_rl.tasks  # noqa: E402,F401
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsp_rl.tasks.flight_terrain import FlightStairsCfg, profile  # noqa: E402

SIZE = (6.0, 4.0)
fl = FlightStairsCfg(proportion=1.0, riser_range=(args.riser, args.riser), start="bottom",
                     variant=args.variant, size=SIZE)
P = profile(fl, 0.0)
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=1)
cfg.seed = args.seed
cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    seed=args.seed, size=SIZE, border_width=20.0, num_rows=1, num_cols=1, horizontal_scale=0.05,
    vertical_scale=0.005, slope_threshold=0.75, use_cache=False, curriculum=True, sub_terrains={"flight": fl})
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
c.heading_command, c.rel_heading_envs, c.heading_control_stiffness = True, 1.0, 1.0
c.ranges.heading, c.ranges.ang_vel_z = (0.0, 0.0), (-0.5, 0.5)
c.pursuit_fraction = 0.0
if hasattr(c, "free_vy"):
    c.free_vy = 0.0
    c.flat_vx, c.flat_vy, c.flat_wz, c.flat_standing = (args.speed, args.speed), (0.0, 0.0), (0.0, 0.0), 0.0
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (args.yaw0, args.yaw0)}
cfg.scene.base_ground = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base_link", history_length=1,
                                         filter_prim_paths_expr=["/World/ground/terrain/mesh"])
p = cfg.sim.physx                      # one robot: shrink the PhysX GPU buffers (sized for 2048)
p.gpu_max_rigid_contact_count = 2 ** 18
p.gpu_max_rigid_patch_count = 2 ** 14
p.gpu_found_lost_pairs_capacity = 2 ** 14
p.gpu_found_lost_aggregate_pairs_capacity = 2 ** 16
p.gpu_total_aggregate_pairs_capacity = 2 ** 14
p.gpu_collision_stack_size = 2 ** 22
p.gpu_heap_capacity = 2 ** 22
p.gpu_temp_buffer_capacity = 2 ** 20
p.gpu_max_num_partitions = 2
# positions relative to the env origin, which is the start: 0.5 m into the tile, on the centre line
ox = P["origin"][0]
x_top0, x_top1, x_last = P["top"][0] - ox, P["top"][1] - ox, P["last"] - ox
mid = x_last / 2
# The flight is 4 m wide and up to 1.1 m high: the side camera looks down from above its edge.
VIEWS = {"side": ((mid, 3.6, 2.3), (mid, 0.0, 0.45)),
         "quarter": ((-1.0, 2.6, 1.5), (mid, 0.0, 0.3)),
         "rear": ((-1.6, -0.6, 1.4), (mid, 0.0, 0.5))}
cfg.viewer.resolution = (1280, 720)
cfg.viewer.origin_type = "env"
cfg.viewer.env_index = 0
if args.view == "close":                # follows the robot from its side, 0.8 m away, at step height
    cfg.viewer.origin_type, cfg.viewer.asset_name = "asset_root", "robot"
    cfg.viewer.eye, cfg.viewer.lookat = (0.05, -0.8, 0.12), (0.05, 0.0, -0.02)
else:
    cfg.viewer.eye, cfg.viewer.lookat = VIEWS[args.view]

env = gym.make(args.task, cfg=cfg, render_mode="rgb_array")
env_u = env.unwrapped

# The terrain is one white mesh: colour each step with a visual-only box 1 mm above it.
o = env_u.scene.env_origins[0].tolist()
colors = [(0.20, 0.45, 0.80), (0.95, 0.60, 0.15), (0.20, 0.65, 0.40), (0.85, 0.30, 0.30)]
for i, (x0, x1, h) in enumerate(P["segments"]):
    box = sim_utils.CuboidCfg(size=(x1 - x0 - 0.002, 1.6, 0.002),
                              visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colors[i % len(colors)]))
    box.func(f"/World/FlightOverlay/step_{i}", box, translation=(o[0] - ox + (x0 + x1) / 2, o[1], h + 0.001))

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
FRAMES = sorted(float(v) for v in args.frames.split(",") if v)

robot = env_u.scene["robot"]
OVER = {}
if args.overlap:
    # Mesh vertices of every link (its STL, in the link frame) against the known step profile. The depth of
    # a vertex is how far it is inside the terrain solid: the smaller of its depth below the tread and its
    # distance behind the nearest riser face. The simulation collides convex hulls of these meshes.
    import numpy as np
    mesh_dir = REPO / "src/rsp_description/meshes/body"
    seg = torch.tensor([(0.0, P["first"], 0.0)] + list(P["segments"]) + [(P["last"], 1e3, 0.0)], device="cuda:0")
    for bi, name in enumerate(robot.body_names):
        f = mesh_dir / f"{name}.STL"
        if not f.exists():
            continue
        raw = np.fromfile(f, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
        v = np.unique(raw["v"].reshape(-1, 3).round(4), axis=0)
        OVER[name] = [bi, torch.tensor(v[:: max(1, len(v) // 4000)], device="cuda:0"), 0.0, 0.0, 0]
    from isaaclab.utils.math import quat_apply

    def overlap(t):
        for name, rec in OVER.items():
            bi, v = rec[0], rec[1]
            w = quat_apply(robot.data.body_quat_w[0, bi].expand(len(v), 4), v) + robot.data.body_pos_w[0, bi]
            x = w[:, 0] - o[0] + ox
            k = (x[:, None] >= seg[None, :, 0]).sum(dim=1).clamp(1, len(seg)) - 1
            below = seg[k, 2] - (w[:, 2] - o[2])
            hk = seg[k, 2]
            lo = torch.where(seg[(k - 1).clamp(min=0), 2] < hk, x - seg[k, 0], torch.full_like(x, 1e3))
            hi = torch.where(seg[(k + 1).clamp(max=len(seg) - 1), 2] < hk, seg[k, 1] - x, torch.full_like(x, 1e3))
            d = torch.minimum(below, torch.minimum(lo, hi)).max().item()
            if d > rec[2]:
                rec[2], rec[3] = d, t
            rec[4] += int(d > 0.005)
ground = env_u.scene.sensors["base_ground"]
base = robot.body_names.index("base_link")
obs = env.reset()[0]["policy"]
x0 = robot.data.body_pos_w[0, base, 0].item()
fps = round(1.0 / env_u.step_dt)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
writer = None
top_t = far_t = None
touch_steps, tilt_max, ended, end_t = 0, 0.0, "time", 0.0
with torch.inference_mode():
    for k in range(int(args.secs / env_u.step_dt)):
        t = k * env_u.step_dt
        obs, _, term, trunc, _ = env.step(policy(obs))
        obs = obs["policy"]
        if bool(term[0] | trunc[0]):
            ended = "tipped over" if bool(term[0]) else "time"
            break                       # the env has already reset the robot
        x = robot.data.body_pos_w[0, base, 0].item() - x0
        touch_steps += int(ground.data.force_matrix_w[0, 0, 0, :].norm().item() > 1.0)
        tilt_max = max(tilt_max, torch.acos((-robot.data.projected_gravity_b[0, 2]).clamp(-1, 1)).item())
        if top_t is None and x >= x_top0 + 0.25:
            top_t = t
        if far_t is None and x >= x_last + 0.35:
            far_t = t
        if OVER:
            overlap(t)
        frame = env.render()
        if writer is None:
            h, w = frame.shape[:2]
            writer = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "22", args.out], stdin=subprocess.PIPE)
        writer.stdin.write(frame[..., :3].tobytes())
        if FRAMES and t >= FRAMES[0]:
            import imageio.v2 as iio  # noqa: E402
            iio.imwrite(f"{os.path.splitext(args.out)[0]}_t{FRAMES.pop(0):04.1f}.png", frame[..., :3])
        end_t = t
        if far_t is not None and t > far_t + 1.5:
            ended = "far side"
            break
writer.stdin.close()
writer.wait()
r = lambda v: "none" if v is None else f"{v:.1f}"  # noqa: E731
import math  # noqa: E402
print(f"RESULT riser={args.riser:.3f} variant={args.variant} steps={len(P['risers_up'])} "
      f"riser_max_up={P['risers_up'].max():.3f} riser_max_down={P['risers_down'].max():.3f} height={P['height']:.2f} "
      f"t_top={r(top_t)} t_far={r(far_t)} ended={ended.replace(' ', '_')} t_end={end_t:.1f} "
      f"body_touch_s={touch_steps * env_u.step_dt:.2f} tilt_max_deg={math.degrees(tilt_max):.0f} out={args.out}", flush=True)
for name, rec in OVER.items():
    print(f"OVERLAP link={name} max_mm={rec[2] * 1000:.1f} at_s={rec[3]:.1f} time_over_5mm_s={rec[4] * env_u.step_dt:.2f}", flush=True)
os._exit(0)  # Isaac app.close() can hang
