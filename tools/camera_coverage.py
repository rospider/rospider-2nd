#!/usr/bin/env python3
"""Can the arm depth camera see the v3V front height map? Geometry only, no robot.

Forward kinematics of src/rsp_description/urdf/rospider.urdf from base_link to the camera
optical frame for an arm pose in servo pulses (500 = 0 rad, 240 deg / 1000, arm directions
all +, hardware.yaml), then, for each front-scan cell (walk_v3.py FRONT_SCAN: 9 x 9, x
0.10-0.50 m, y +-0.20 m), whether the ground point (base_link 0.077 m above flat ground,
the stance) and the top of a 56 mm step there fall inside the depth field of view and range.

  ./rospider shell "python3 /home/dev/rospider/tools/camera_coverage.py [--hfov 58 --vfov 45 --min_range 0.15]"

The field of view and minimum range defaults are placeholders; measure them on the robot
(docs/design/deployment.md check 4).
"""
import argparse
import math
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RPT = math.radians(240.0) / 1000
POSES = {   # hardware.yaml arm_walk_pulses / servo_map ARM_POSES (earlier repository)
    "forward": {"joint1": 500, "joint2": 810, "joint3": 180, "joint4": 150, "joint5": 500},
    "look_down": {"joint1": 500, "joint2": 720, "joint3": 130, "joint4": 150, "joint5": 500},
}


def rot(rpy):
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_angle(ax, a):
    ax = ax / np.linalg.norm(ax)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def load(urdf):
    s = Path(urdf).read_text()
    joints = {}
    for m in re.finditer(r'<joint name="([^"]+)" type="([^"]+)">(.*?)</joint>', s, re.S):
        b = m.group(3)
        o = re.search(r"<origin([^/]*)/>", b).group(1)
        xyz = np.array([float(v) for v in re.search(r'xyz="([^"]+)"', o).group(1).split()])
        rp = re.search(r'rpy="([^"]+)"', o)
        rpy = [float(v) for v in rp.group(1).split()] if rp else [0.0, 0.0, 0.0]
        ax = re.search(r'axis xyz="([^"]+)"', b)
        joints[re.search(r'child link="([^"]+)"', b).group(1)] = (
            m.group(1), m.group(2), re.search(r'parent link="([^"]+)"', b).group(1), xyz, rpy,
            np.array([float(v) for v in ax.group(1).split()]) if ax else np.array([0.0, 0.0, 1.0]))
    return joints


def pose_of(joints, link, q):
    if link not in joints or link == "base_link":
        return np.eye(4)
    name, typ, parent, xyz, rpy, ax = joints[link]
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot(rpy), xyz
    if typ in ("revolute", "continuous"):
        j = np.eye(4)
        j[:3, :3] = axis_angle(ax, q.get(name, 0.0))
        m = m @ j
    return pose_of(joints, parent, q) @ m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hfov", type=float, default=58.0)
    ap.add_argument("--vfov", type=float, default=45.0)
    ap.add_argument("--min_range", type=float, default=0.15)
    ap.add_argument("--max_range", type=float, default=1.5)
    ap.add_argument("--frame", default="depth_cam_frame", help="optical frame (z forward, y down)")
    ap.add_argument("--x0", type=float, default=0.30, help="scan grid centre ahead of base_link (walk_v3 FRONT_SCAN x0)")
    ap.add_argument("--pose", default="", help="extra arm pose joint2,joint3,joint4 in pulses")
    ap.add_argument("--heights", default="0,0.056", help="terrain heights above the robot's floor [m], comma list")
    ap.add_argument("--search", action="store_true",
                    help="grid over joint2/3/4 pulses for the pose that sees the most ground cells")
    a = ap.parse_args()
    joints = load(REPO / "src/rsp_description/urdf/rospider.urdf")
    xs, ys = np.linspace(a.x0 - 0.20, a.x0 + 0.20, 9), np.linspace(-0.20, 0.20, 9)
    if a.search:
        search(a, joints, xs, ys)
        return
    poses = dict(POSES)
    if a.pose:
        j2, j3, j4 = (int(v) for v in a.pose.split(","))
        poses[f"pose {a.pose}"] = {"joint1": 500, "joint2": j2, "joint3": j3, "joint4": j4, "joint5": 500}
    for pose, pulses in poses.items():
        q = {k: (v - 500) * RPT for k, v in pulses.items()}
        t = pose_of(joints, a.frame, q)
        z = t[:3, 2]
        pitch = math.degrees(math.atan2(-z[2], math.hypot(z[0], z[1])))
        print(f"{pose}: camera at base x {t[0, 3]:+.3f} y {t[1, 3]:+.3f} z {t[2, 3]:+.3f} m "
              f"(height above ground {t[2, 3] + 0.077:.3f}), looking {pitch:.1f} deg down")
        inv = np.linalg.inv(t)
        for label, h in ((f"+{float(v) * 1000:.0f} mm", -0.077 + float(v)) for v in a.heights.split(",")):
            seen = np.zeros((len(ys), len(xs)), dtype=bool)
            for j, y in enumerate(ys):
                for i, x in enumerate(xs):
                    p = inv @ np.array([x, y, h, 1.0])
                    if p[2] <= 0:
                        continue
                    ok = (abs(math.degrees(math.atan2(p[0], p[2]))) <= a.hfov / 2
                          and abs(math.degrees(math.atan2(p[1], p[2]))) <= a.vfov / 2
                          and a.min_range <= np.linalg.norm(p[:3]) <= a.max_range)
                    seen[j, i] = ok
            rows = [x for i, x in enumerate(xs) if seen[:, i].any()]
            print(f"  {label:15s}: {seen.mean() * 100:5.1f} % of cells visible; "
                  f"x from {min(rows):.2f} m" if rows else f"  {label:15s}: no cell visible")
            print("    x " + " ".join(f"{x:.2f}" for x in xs))
            print("    seen " + " ".join(f"{int(seen[:, i].sum()):4d}" for i in range(len(xs))) + "  (of 9 per column)")


BODY = (0.112, 0.068, -0.035, 0.065)   # base_link box half x, half y, z min, z max (hardware.yaml body_box, approx.)


def visible(a, t, inv, x, y, h):
    p = inv @ np.array([x, y, h, 1.0])
    if p[2] <= 0:
        return False
    if not (abs(math.degrees(math.atan2(p[0], p[2]))) <= a.hfov / 2
            and abs(math.degrees(math.atan2(p[1], p[2]))) <= a.vfov / 2
            and a.min_range <= np.linalg.norm(p[:3]) <= a.max_range):
        return False
    c = t[:3, 3]
    for s in np.linspace(0.05, 0.95, 19):           # line of sight through the body box
        q = c + s * (np.array([x, y, h]) - c)
        if abs(q[0]) < BODY[0] and abs(q[1]) < BODY[1] and BODY[2] < q[2] < BODY[3]:
            return False
    return True


def search(a, joints, xs, ys):
    best = []
    for j2 in range(600, 1001, 25):
        for j3 in range(0, 501, 25):
            for j4 in range(0, 1001, 25):
                q = {"joint1": 0.0, "joint2": (j2 - 500) * RPT, "joint3": (j3 - 500) * RPT,
                     "joint4": (j4 - 500) * RPT, "joint5": 0.0}
                t = pose_of(joints, a.frame, q)
                if t[2, 3] + 0.077 < 0.15:       # keep the camera well above the ground
                    continue
                inv = np.linalg.inv(t)
                hs = [-0.077 + float(v) for v in a.heights.split(",")]
                n = sum(visible(a, t, inv, x, y, h) for h in hs for x in xs for y in ys)
                near = sum(visible(a, t, inv, x, y, hs[0]) for x in xs[:4] for y in ys)
                best.append((n, near, -abs(j2 - 810) - abs(j3 - 180) - abs(j4 - 150), j2, j3, j4, t))
    best.sort(key=lambda b: b[:3], reverse=True)
    print(f"fov {a.hfov} x {a.vfov} deg, range {a.min_range}-{a.max_range} m; cells visible of 81 x {len(a.heights.split(','))} "
          f"(grid at each of the heights {a.heights} m)")
    for n, near, _, j2, j3, j4, t in best[:8]:
        z = t[:3, 2]
        pitch = math.degrees(math.atan2(-z[2], math.hypot(z[0], z[1])))
        print(f"  joint2 {j2} joint3 {j3} joint4 {j4}: {n:3d} (x<=0.25: {near:2d}/36)  camera x {t[0, 3]:+.3f} "
              f"height {t[2, 3] + 0.077:.3f} m, {pitch:.0f} deg down")


if __name__ == "__main__":
    main()
