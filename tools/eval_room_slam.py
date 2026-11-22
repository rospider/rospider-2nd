#!/usr/bin/env python3
"""Reads what rsp_sim_io room_replay wrote and says how well the stack localised (numpy only).

    python3 tools/eval_room_slam.py <out prefix> [more prefixes ...]

The map and odom frames start wherever the stack started, so each estimate is first laid over
the truth with the one rotation and shift that fit best (all samples). Then: position error
RMS and maximum, heading error RMS, and for the odometry alone the drift per metre walked
(end-point error of the unaligned track started at the true start pose / path length).
With <prefix>_map.npz: the map's size and how much of it is wall or free.
"""
import math
import sys

import numpy as np


def fit(est, true):
    """Rotation angle and shift that put est (N, 2) on true (N, 2) best."""
    ce, ct = est.mean(0), true.mean(0)
    H = (est - ce).T @ (true - ct)
    a = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return a, R, ct - R @ ce


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


for prefix in sys.argv[1:]:
    d = np.genfromtxt(prefix + ".csv", delimiter=",", names=True)
    true = np.stack([d["true_x"], d["true_y"]], 1)
    path = float(np.linalg.norm(np.diff(true, axis=0), axis=1).sum())
    print(f"{prefix}: {len(d)} samples, {d['t'][-1]:.0f} s, path {path:.1f} m")
    for name in ("map", "odom"):
        ok = np.isfinite(d[name + "_x"])
        if ok.sum() < 10:
            print(f"  {name:4s}: no estimate ({ok.sum()} samples)")
            continue
        est = np.stack([d[name + "_x"][ok], d[name + "_y"][ok]], 1)
        a, R, t = fit(est, true[ok])
        e = np.linalg.norm(est @ R.T + t - true[ok], axis=1)
        ey = wrap(d[name + "_yaw"][ok] + a - d["true_yaw"][ok])
        line = (f"  {name:4s}: position error RMS {math.sqrt((e ** 2).mean()):.3f} m, max {e.max():.3f} m, "
                f"heading error RMS {math.degrees(math.sqrt((ey ** 2).mean())):.1f} deg, estimate for {ok.mean() * 100:.0f} % of the samples")
        if name == "odom":
            i0 = int(np.argmax(ok))
            a0 = d["true_yaw"][i0] - d["odom_yaw"][i0]
            R0 = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]])
            end = (est[-1] - est[0]) @ R0.T + true[ok][0]
            drift = float(np.linalg.norm(end - true[ok][-1]))
            line += f"; end-point drift {drift:.2f} m = {100 * drift / path:.1f} % of the path, heading drift {math.degrees(wrap(d['odom_yaw'][ok][-1] + a0 - d['true_yaw'][ok][-1])):+.0f} deg"
        print(line)
    try:
        m = np.load(prefix + "_map.npz")
        g = m["data"]
        r = float(m["resolution"])
        print(f"  map : {g.shape[1] * r:.1f} x {g.shape[0] * r:.1f} m at {r:.2f} m, wall {int((g > 50).sum())} cells, free {(g == 0).sum() * r * r:.1f} m2, unknown {(g < 0).mean() * 100:.0f} %")
    except FileNotFoundError:
        print("  map : not saved")
