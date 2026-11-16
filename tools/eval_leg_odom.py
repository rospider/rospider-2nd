#!/usr/bin/env python3
"""Leg odometry (src/rsp_odom) against the true motion of a simulated walk.

Input: a recording from rl/scripts/record_odom.py. For every fixed command it prints the true
mean body velocity, the odometry's, the error of the distance walked, and what "command x
ratio" (the earlier plan) would have given. Joint readings are degraded as the real bus would:

  --mode fresh    every joint read every tick
         robin    six joints read per tick (each joint every third tick), spread over the tick,
                  and interpolated to a common time by JointTrack
  --count         servo resolution in degrees (0.24 = one count of the bus servos; 0 = exact)

  python3 tools/eval_leg_odom.py data/outputs/v5/odom/rec.npz [--mode robin] [--count 0.24]
"""
import argparse
import math
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src/rsp_odom"))
from rsp_odom.core import JointTrack, LegOdometry, rot_z  # noqa: E402
from rsp_odom.kinematics import LEGS, PARTS, LegKinematics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rec")
ap.add_argument("--mode", default="fresh", choices=["fresh", "robin"])
ap.add_argument("--count", type=float, default=0.24)
ap.add_argument("--skip", type=float, default=2.0, help="seconds left out at the start")
ap.add_argument("--segment", type=float, default=0.16)
ap.add_argument("--trim", type=float, default=0.04)
args = ap.parse_args()

d = np.load(args.rec, allow_pickle=False)
dt, per = float(d["dt"]), int(d["per"])
names = [str(n) for n in d["joint_names"]]
order = [names.index(f"{p}_{leg}_joint") for leg in LEGS for p in PARTS]      # kinematics order
jp = d["joint_pos"][:, :, order]
T, N = jp.shape[:2]
kin = LegKinematics(REPO / "src/rsp_description/urdf/rospider_walk.urdf")
res = math.radians(args.count)
k0 = int(args.skip / dt)
# cmd x ratio: the per-axis ratios measured on v4 stage 1 (final-plan.md 6.3)
RATIO = np.array([0.97, 0.68, 0.94])

print(f"mode {args.mode}, servo count {args.count} deg, segment {args.segment} s, trim {args.trim}, {T} ticks at {1 / dt:.1f} Hz, {per} robots per command")
print(f"{'command':14s} {'true vx':>8s} {'odom vx':>8s} {'true vy':>8s} {'odom vy':>8s} {'dist err %':>10s} {'end err m':>9s} "
      f"{'cmd dist err %':>14s} {'meas/s':>6s} {'feet':>5s} {'sigma':>6s}")
rows = []
for g, test in enumerate(d["tests"]):
    out = []
    for n in range(g * per, (g + 1) * per):
        odo = LegOdometry(kin, segment_s=args.segment, trim=args.trim)
        tr = JointTrack(18, max_age=0.25)
        pos, last_v, last_t = np.zeros(2), np.zeros(2), None
        cmd_pos, cmd_yaw = np.zeros(2), 0.0
        vs, feet, sig, n_meas = [], [], [], 0
        for k in range(T):
            t = k * dt
            q = jp[k, n] if res == 0 else np.round(jp[k, n] / res) * res
            if args.mode == "fresh":
                tr.push(np.arange(18), q, t)
                tq = t
            else:                                   # legs (k % 3) and (k % 3) + 3 are read this tick
                idx = np.concatenate([np.arange(3 * a, 3 * a + 3) for a in (k % 3, k % 3 + 3)])
                tr.push(idx, q[idx], t - dt + dt * (np.arange(6) + 1) / 6)
                tq = t - 1.5 * dt                   # a time every joint has samples around
            qi, ok = tr.at(tq)
            if args.mode == "fresh" or k < 2:
                gb, gyro, ph = d["grav_b"][k, n], d["gyro_b"][k, n], float(d["phase"][k, n])
            else:                                   # the IMU and the phase at the same time as the joints
                gb = (d["grav_b"][k - 1, n] + d["grav_b"][k - 2, n]) / 2
                gyro = (d["gyro_b"][k - 1, n] + d["gyro_b"][k - 2, n]) / 2
                p1, p2 = float(d["phase"][k - 1, n]), float(d["phase"][k - 2, n])
                ph = p2 + math.remainder(p1 - p2, 2 * math.pi) / 2
            roll, pitch = math.atan2(-gb[1], -gb[2]), math.atan2(gb[0], math.hypot(gb[1], gb[2]))
            m = odo.update(tq, qi, ok, roll, pitch, gyro, ph)
            if k >= k0:
                if k == k0:
                    yaw0_o, p0 = odo.yaw, d["pos_w"][k, n, :2].copy()
                    yaw0_t = float(d["yaw"][k, n])
                pos += rot_z(odo.yaw - yaw0_o)[:2, :2] @ last_v * dt          # hold the last velocity
                c = d["cmd"][n] * RATIO
                cmd_yaw += c[2] * dt
                cmd_pos += rot_z(cmd_yaw)[:2, :2] @ c[:2] * dt
                if m is not None:
                    vs.append(m.v[:2]); feet.append(m.feet); sig.append(math.sqrt(m.cov[0])); n_meas += 1
            if m is not None:
                last_v = m.v[:2]
        true = rot_z(-yaw0_t)[:2, :2] @ (d["pos_w"][-1, n, :2] - p0)
        path = np.linalg.norm(np.diff(d["pos_w"][k0:, n, :2], axis=0), axis=1).sum()
        tv = d["vel_b"][k0:, n, :2].mean(0)
        ov = np.mean(vs, axis=0) if vs else np.zeros(2)
        out.append((tv[0], ov[0], tv[1], ov[1], np.linalg.norm(pos - true) / max(path, 0.05) * 100,
                    np.linalg.norm(pos - true), np.linalg.norm(cmd_pos - true) / max(path, 0.05) * 100,
                    n_meas / ((T - k0) * dt), np.mean(feet) if feet else 0, np.mean(sig) if sig else 0))
    o = np.mean(out, axis=0)
    rows.append(o)
    print(f"{str(test):14s} {o[0]:8.3f} {o[1]:8.3f} {o[2]:8.3f} {o[3]:8.3f} {o[4]:10.1f} {o[5]:9.3f} {o[6]:14.1f} {o[7]:6.1f} {o[8]:5.1f} {o[9]:6.3f}")
print("dist err % = end-point error of the integrated odometry / path length (yaw from the gyro; the last velocity is held "
      "between measurements); cmd dist err % = the same for command x (0.97, 0.68, 0.94)")
