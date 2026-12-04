#!/usr/bin/env python3
"""Look at the construction site set (rsp_rl/tasks/site.py) before using it: renders it from several
viewpoints and draws the plan of the hidden collision/lidar mesh with the props over it.

  ./rospider rl rl/scripts/site_preview.py [--out data/outputs/site]

Writes <out>/view_<name>.png, <out>/views.png (all views), <out>/plan.png, and the ArUco sign texture.
The robot stands at the start (no policy: zero action = default pose).
"""
import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="/home/dev/rospider/data/outputs/site")
parser.add_argument("--task", default="Rsp-ScratchMixed-v1")
parser.add_argument("--res", default="1280,720")
parser.add_argument("--warm", type=int, default=40, help="render frames before each picture (RTX settles)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsp_rl.tasks import site  # noqa: E402

os.makedirs(args.out, exist_ok=True)
play = args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=1)
cfg.events.push_robot = None
for name in ("base_too_low", "base_contact", "bad_orientation", "off_course"):
    if getattr(cfg.terminations, name, None) is not None:
        setattr(cfg.terminations, name, None)
if getattr(cfg, "curriculum", None) is not None and getattr(cfg.curriculum, "terrain_levels", None) is not None:
    cfg.curriculum.terrain_levels = None
corner = site.apply_site(cfg)
W_, H_ = (int(v) for v in args.res.split(","))
cfg.viewer.resolution = (W_, H_)
cfg.viewer.origin_type, cfg.viewer.env_index = "env", 0
env = gym.make(play, cfg=cfg, render_mode="rgb_array")
u = env.unwrapped
env.reset()
origin = u.scene.env_origins[0].cpu().numpy() + np.array([corner[0], corner[1], 0.0])
looks = site.spawn_site_visuals(origin, os.path.join(args.out, "tex"))
zero = torch.zeros(u.action_manager.action.shape, device=u.device)
for _ in range(30):
    env.step(zero)
for _ in range(240):                      # materials and the sky come from the asset server: let them load
    u.sim.render()

D = site.DECK_H
VIEWS = {   # name: eye, look-at (site frame)
    "start_robot_eye": ((0.7, 1.2, 0.42), (5.0, 3.2, 0.25)),
    "yard": ((2.0, 7.2, 1.7), (5.2, 2.0, 0.0)),
    "stairs": ((10.0, 2.4, 0.95), (10.0, 6.2, 0.25)),
    "deck_weld": ((9.75, 7.25, D + 0.42), (10.15, 8.0, D + 0.12)),
    "plan_top": ((6.0, 4.5, 17.0), (6.0, 4.51, 0.0)),
    "overview": ((-1.2, -2.4, 7.5), (6.4, 4.6, 0.0)),
}
import imageio.v2 as imageio  # noqa: E402

shots = {}
for name, (eye, at) in list(VIEWS.items()) * 2:      # twice: the first picture after a big camera jump comes out empty
    e = (corner[0] + eye[0], corner[1] + eye[1], eye[2])
    a = (corner[0] + at[0], corner[1] + at[1], at[2])
    u.viewport_camera_controller.update_view_location(eye=e, lookat=a)
    for _ in range(args.warm):
        u.sim.render()
    env.render()
    img = env.render()
    shots[name] = img
    imageio.imwrite(os.path.join(args.out, f"view_{name}.png"), img)
    print("VIEW", name, img.shape, flush=True)
# all views in one picture (3 x 2)
names = list(VIEWS)
rows = [np.hstack([shots[n] for n in names[i:i + 3]]) for i in (0, 3)]
grid = np.vstack(rows)
imageio.imwrite(os.path.join(args.out, "views.png"), grid[::2, ::2])

# plan: hidden collision mesh footprints and heights
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

fig, ax = plt.subplots(figsize=(12, 9.5))
ax.add_patch(Rectangle((0, 0), site.SITE[0], site.SITE[1], fill=False, lw=2))
for it in site.LAYOUT:
    if it.shape == "box":
        sx, sy, h = it.size
        top = it.z0 + h
        ax.add_patch(Rectangle((it.c[0] - sx / 2, it.c[1] - sy / 2), sx, sy, alpha=0.55,
                               color="tab:red" if top > 0.3 else "tab:orange", lw=0))
        if it.kind not in ("rail_post", "hoarding"):
            ax.text(it.c[0], it.c[1], f"{it.kind}\n{top:.2f}", fontsize=6, ha="center", va="center")
    elif it.shape in ("cyl", "cone"):
        r = it.size[0]
        ax.add_patch(Circle(it.c, r, alpha=0.55, color="tab:red"))
        ax.text(it.c[0], it.c[1], it.kind, fontsize=6, ha="center")
ax.plot(*site.START, "g^", ms=12)
ax.text(site.START[0] + 0.15, site.START[1], "start", color="g")
ax.plot(site.WELD_C[0], site.WELD_C[1], "b*", ms=14)
ax.plot(site.MARKER_C[0], site.MARKER_C[1], "ks", ms=8)
ax.text(site.MARKER_C[0] + 0.1, site.MARKER_C[1] - 0.2, f"ArUco {site.MARKER_ID}", fontsize=8)
for name, (eye, at) in VIEWS.items():
    if name != "plan_top":
        ax.annotate("", xy=at[:2], xytext=eye[:2], arrowprops=dict(arrowstyle="->", color="gray", lw=0.7))
        ax.text(eye[0], eye[1], name, fontsize=7, color="gray")
ax.set_xlim(-1.6, site.SITE[0] + 1.6); ax.set_ylim(-1.6, site.SITE[1] + 1.6); ax.set_aspect("equal"); ax.grid(alpha=0.3)
ax.set_title("site: hidden collision / lidar mesh (red: above 0.3 m, seen by the 2D lidar; orange: lower) and view directions; "
             f"steps {site.STEPS - 1} x {site.RISER * 100:.1f} cm to the deck at {site.DECK_H:.3f} m", fontsize=9)
fig.savefig(os.path.join(args.out, "plan.png"), dpi=110, bbox_inches="tight")
print("SITE_PREVIEW_END", args.out, flush=True)
env.close()
app.close()
