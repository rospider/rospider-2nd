#!/usr/bin/env python3
"""Prints what happened on the stairs segments of a room run: from <prefix>_sim.npz (truth at
the policy rate) the pose around each stretch where the height changes, and where it ended.
  python3 tools/stairs_trace.py data/outputs/nav/<name>        (in the ROS container: needs numpy)
"""
import sys

import numpy as np

d = np.load(sys.argv[1] + "_sim.npz")
keys = d.files
if len(sys.argv) > 2:
    print({k: d[k].shape for k in keys})
t, pos, yaw = d["t"], d["pos"], np.degrees(d["yaw"])
sx, sy = d["start"][:2]
x, y, z = pos[:, 0] + sx, pos[:, 1] + sy, pos[:, 2]
z0 = np.median(z[:50])
step = max(1, int(0.5 / np.median(np.diff(t))))
moving = np.abs(z - z0) > 0.03
print(f"start height {z0:.3f} m; resets {d['resets']}")
last = None
for i in range(0, len(t), step):
    on = abs(z[i] - (last if last is not None else z0)) > 0.02 or (i + step < len(t) and abs(z[i + step] - z[i]) > 0.01)
    if on:
        cmd = d["cmd"][i] if "cmd" in keys else (np.nan,) * 3
        print(f"t {t[i]:6.1f}  x {x[i]:5.2f}  y {y[i]:5.2f}  z {z[i] - z0:+.3f}  yaw {yaw[i]:+6.1f}  cmd {cmd[0]:+.2f} {cmd[2]:+.2f}")
    last = z[i]
