#!/usr/bin/env python3
"""Draws what rsp_sim_io room_replay wrote: the SLAM map with the true room, the true path and
the estimated paths laid over it (matplotlib).

    python3 tools/plot_room_slam.py <recording .npz> <out prefix> [<picture .png>]
"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

rec, prefix = np.load(sys.argv[1]), sys.argv[2]
png = sys.argv[3] if len(sys.argv) > 3 else prefix + ".png"
d = np.genfromtxt(prefix + ".csv", delimiter=",", names=True)
true = np.stack([d["true_x"], d["true_y"]], 1)


def fit(est, tr):
    ce, ct = est.mean(0), tr.mean(0)
    H = (est - ce).T @ (tr - ct)
    a = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return R, ct - R @ ce


fig, ax = plt.subplots(figsize=(8, 6.5))
ok = np.isfinite(d["map_x"])
R, t = fit(np.stack([d["map_x"][ok], d["map_y"][ok]], 1), true[ok])
try:
    m = np.load(prefix + "_map.npz")
    g, r, o = m["data"], float(m["resolution"]), m["origin"]
    ys, xs = np.nonzero(g > 50)
    pts = np.stack([o[0] + (xs + 0.5) * r, o[1] + (ys + 0.5) * r], 1) @ R.T + t
    ax.plot(pts[:, 0], pts[:, 1], "s", ms=2.2, color="0.25", label="SLAM map: wall cells")
except FileNotFoundError:
    pass
cx, cy = rec["corner"]
W, H = rec["room"]
ax.plot([cx, cx + W, cx + W, cx, cx], [cy, cy, cy + H, cy + H, cy], color="tab:green", lw=1.2, label="true walls and boxes")
for bx, by, sx, sy in rec["boxes"]:
    x0, y0 = cx + bx - sx / 2, cy + by - sy / 2
    ax.plot([x0, x0 + sx, x0 + sx, x0, x0], [y0, y0, y0 + sy, y0 + sy, y0], color="tab:green", lw=1.2)
ax.plot(true[:, 0], true[:, 1], color="tab:blue", lw=1.5, label="true path")
est = np.stack([d["map_x"][ok], d["map_y"][ok]], 1) @ R.T + t
ax.plot(est[:, 0], est[:, 1], color="tab:red", lw=1.0, ls="--", label="SLAM estimate (map frame)")
ok2 = np.isfinite(d["odom_x"])
if ok2.sum() > 10:
    i0 = int(np.argmax(ok2))
    a0 = d["true_yaw"][i0] - d["odom_yaw"][i0]
    R0 = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]])
    od = np.stack([d["odom_x"][ok2], d["odom_y"][ok2]], 1)
    od = (od - od[0]) @ R0.T + true[ok2][0]
    ax.plot(od[:, 0], od[:, 1], color="tab:orange", lw=1.0, label="odometry alone (from the true start)")
ax.set_aspect("equal")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
ax.set_title(prefix.split("/")[-1])
fig.tight_layout()
fig.savefig(png, dpi=130)
print("wrote", png)
