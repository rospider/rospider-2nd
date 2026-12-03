#!/usr/bin/env python3
"""Estimate-vs-truth errors of one drive (rsp_nav visit_places trace), split by what the robot was doing.
    python3 tools/nav_trace_stats.py <prefix>...
"""
import sys

import numpy as np

for prefix in sys.argv[1:]:
    t = np.genfromtxt(prefix + "_trace.csv", delimiter=",", names=True)
    ok = np.isfinite(t["est_x"])
    t = t[ok]
    pos = np.hypot(t["est_x"] - t["true_x"], t["est_y"] - t["true_y"])
    yaw = np.degrees(np.arctan2(np.sin(t["est_yaw"] - t["true_yaw"]), np.cos(t["est_yaw"] - t["true_yaw"])))
    wz = np.degrees(np.gradient(np.unwrap(t["true_yaw"]), t["t"]))
    turn, still = np.abs(wz) > 10, np.abs(wz) < 3
    f = lambda v: f"{np.sqrt((v ** 2).mean()):.3f}/{np.abs(v).max():.3f}"  # noqa: E731
    if "odom_yaw" in t.dtype.names:
        dy = lambda a: np.degrees(np.gradient(np.unwrap(a), t["t"]))  # noqa: E731
        m = np.abs(wz) > 10
        print(f"    odom yaw rate / true yaw rate while turning: {np.polyfit(wz[m], dy(t['odom_yaw'])[m], 1)[0]:.3f}; "
              f"map->odom yaw correction: std {np.degrees(np.std(np.unwrap(t['est_yaw'] - t['odom_yaw']))):.1f} deg")
    print(f"{prefix.split('/')[-1]}: pos RMS/max {f(pos)} m, yaw RMS/max {f(yaw)} deg, yaw mean {yaw.mean():+.1f}; "
          f"turning ({turn.mean():.0%}) yaw mean {yaw[turn].mean():+.1f} RMS {np.sqrt((yaw[turn] ** 2).mean()):.1f}; "
          f"yaw err vs turn rate corr {np.corrcoef(yaw, wz)[0, 1]:+.2f}, slope {np.polyfit(wz, yaw, 1)[0]:+.3f} s")
