#!/usr/bin/env python3
"""Draws one autonomous drive in the simulated room (rsp_nav visit_places): the room, the true
path, the path the stack believed (map estimate), the places and where the robot stopped.

    python3 tools/plot_room_nav.py <prefix> [<picture .png>]      prefix: data/outputs/nav/<name>
Reads <prefix>_trace.csv, <prefix>_places.csv, <prefix>_sim.npz (the room) and the place table
src/rsp_nav/config/places_room.yaml. Prints the estimate-vs-truth error over the run.
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

prefix = sys.argv[1]
png = sys.argv[2] if len(sys.argv) > 2 else prefix + ".png"
t = np.genfromtxt(prefix + "_trace.csv", delimiter=",", names=True)
sim = np.load(prefix + "_sim.npz")
rows = list(csv.DictReader(open(prefix + "_places.csv")))
places = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(
    r"^\s+(\w+):\s+\[([-\d.]+),\s*([-\d.]+),", (Path(__file__).parents[1] / "src/rsp_nav/config/places_room.yaml").read_text(), re.M)}
fig, ax = plt.subplots(figsize=(8, 6.6))
rx, ry = sim["room"]
ax.add_patch(plt.Rectangle((0, 0), rx, ry, fill=False, lw=2, color="k"))
for cx, cy, sx, sy in sim["boxes"][:, :4]:
    ax.add_patch(plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="0.55"))
ax.plot(t["true_x"], t["true_y"], color="#1f77b4", lw=1.6, label="true path")
ax.plot(t["est_x"], t["est_y"], color="#d62728", lw=1.0, ls="--", label="map estimate")
for name, (x, y) in places.items():
    ax.add_patch(plt.Circle((x, y), 0.15, fill=False, color="#2ca02c", lw=1.2))
    ax.text(x + 0.17, y + 0.12, name, fontsize=8, color="#2ca02c")
for i, r in enumerate(rows):
    g = t["goal"] == i
    if g.any():
        ax.plot(t["true_x"][g][-1], t["true_y"][g][-1], "o", ms=5, color="#1f77b4" if r["result"] == "succeeded" else "#d62728")
ok = sum(r["result"] == "succeeded" and float(r["true_err_m"]) <= 0.15 for r in rows)
err = np.hypot(t["est_x"] - t["true_x"], t["est_y"] - t["true_y"])
err = err[np.isfinite(err)]
ax.set_title(f"{Path(prefix).name}: {ok}/{len(rows)} places within 0.15 m, {t['t'][-1]:.0f} s, "
             f"estimate error RMS {np.sqrt((err ** 2).mean()):.3f} m, max {err.max():.3f} m", fontsize=10)
ax.set_aspect("equal")
ax.set_xlim(-0.3, rx + 0.3)
ax.set_ylim(-0.3, ry + 0.3)
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(png, dpi=130)
print(f"{Path(prefix).name}: places {ok}/{len(rows)}, estimate vs truth RMS {np.sqrt((err ** 2).mean()):.3f} m max {err.max():.3f} m, "
      f"arrival error max {max(float(r['true_err_m']) for r in rows):.3f} m, wrote {png}")
