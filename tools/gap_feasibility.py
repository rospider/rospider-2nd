#!/usr/bin/env python3
"""How well can the robot know the distance between its tool and a fillet seam? (board-plan.md 5)

Geometry only (URDF + the camera's data sheet), no simulator. For the simulator's work piece
(seam 0.36 m ahead of base_link, 0.05 m below, across the robot, 150 mm) and the laser tool of
final-plan 8.5 as an example of a tool that marks the surface:

  1. view pose: camera distance to the seam, depth noise there (data sheet 3 mm at 0.5 m, ~z^2)
  2. along a planned pass: camera-to-surface distance at the tool tip (can depth see it: >= 0.3 m?)
  3. forward kinematics: tip error from one servo pulse per joint, and from links 1 % / 5 % long
  4. laser spot triangulation: mm of standoff per pixel of spot position along the pass

  ./rospider shell "cd /home/dev/rospider && PYTHONPATH=src/rsp_arm python3 tools/gap_feasibility.py"
"""
import math
from pathlib import Path

import numpy as np

from rsp_arm.gap import beam_in_camera, mm_per_px, pose, project, seam_gap
from rsp_arm.kinematics import Arm
from rsp_arm.seam import Seam
from rsp_arm.weld import PASS, WeldParams, plan_weld, view_pose

URDF = Path(__file__).resolve().parents[1] / "src" / "rsp_description" / "urdf" / "rospider.urdf"
W, H, HFOV = 640, 400, math.radians(71.0)
F = W / 2 / math.tan(HFOV / 2)
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
PULSE = math.radians(240.0) / 1000
LASER_X, LASER_EXIT, SPOT = 0.014, 0.1571, 0.050        # final-plan 8.5: spot 50 mm past the exit


def sigma_depth(z):
    return 0.003 * (z / 0.5) ** 2


def main():
    s2 = math.sqrt(0.5)
    a, b = np.array([0.36, -0.075, -0.05]), np.array([0.36, 0.075, -0.05])
    # floor (+z) and a wall standing behind the seam, facing the robot (-x)
    seam = Seam(a, b, (b - a) / np.linalg.norm(b - a), (np.array([0, 0, 1.0]), np.array([-1.0, 0, 0])),
                np.array([-s2, 0, s2]), 90.0, 0.0, 100)
    cam = Arm(URDF, tip="depth_cam_frame")
    tool = Arm(URDF, tool=(LASER_X, 0.0, LASER_EXIT - 0.08 + SPOT))

    print("== 1. view pose")
    v = view_pose(cam, 0.5 * (a + b))
    if v is None:
        print("no view pose >= 0.31 m")
    else:
        q, miss, d = v
        print(f"camera {d:.3f} m from the seam's middle (miss {miss * 1e3:.1f} mm); depth noise there "
              f"{sigma_depth(d) * 1e3:.1f} mm per pixel (data sheet, ~z^2)")
        Tc = pose(cam, q)
        for p, name in ((a, "end a"), (b, "end b")):
            pc = np.linalg.inv(Tc) @ np.append(p, 1.0)
            uv = project(K, pc[:3])
            print(f"  {name}: {pc[2]:.3f} m deep, pixel ({uv[0]:.0f}, {uv[1]:.0f}) of {W} x {H}")

    print("== 2. a planned pass (standoff 0: the laser spot on the seam)")
    plan = plan_weld(tool, seam, WeldParams(standoff=0.0))
    print(f"plan ok={plan.ok} {plan.reason} pitch {math.degrees(plan.pitch):.0f} deg")
    if not plan.ok:
        return
    Qp = plan.Q[plan.phase == PASS]
    gaps = np.array([[g.side, g.standoff] for g in (seam_gap(seam, pose(tool, q)[:3, 3]) for q in Qp)]) * 1e3
    print(f"  planned tip vs seam over {len(Qp)} samples: side {np.abs(gaps[:, 0]).max():.2f}, "
          f"standoff {np.abs(gaps[:, 1]).max():.2f} mm at most (plan only, no servo)")
    # the beam is fixed in link5 and the camera in link4: in the camera frame the beam is the same all
    # along the pass (joint5 = 0); the spot slides along it when the real standoff changes
    q = Qp[len(Qp) // 2]
    Tc = pose(cam, q[:4])
    o, d = beam_in_camera(Tc, pose(Arm(URDF, tool=(LASER_X, 0.0, LASER_EXIT - 0.08)), q), np.zeros(3), [0, 0, 1.0])
    for t in (0.03, 0.05, 0.07):
        p = o + t * d
        uv = project(K, p)
        inside = 0 <= uv[0] < W and 0 <= uv[1] < H
        print(f"  spot {t * 1e3:.0f} mm past the exit: {p[2]:.3f} m deep -> depth "
              f"{'usable' if p[2] >= 0.3 else 'NOT usable (< 0.3 m)'}; pixel ({uv[0]:.0f}, {uv[1]:.0f}) "
              f"{'in' if inside else 'OUT OF'} the image; triangulation {mm_per_px(K, o, d, t):.2f} mm per pixel")
    print(f"  camera-to-exit distance {np.linalg.norm(o) * 1e3:.0f} mm (the fixed part to calibrate with fit_beam)")

    print("== 3. forward kinematics error at the pass's middle")
    q = Qp[len(Qp) // 2]
    p0 = pose(tool, q)[:3, 3]
    for k in range(4):
        dq = np.zeros(5)
        dq[k] = PULSE
        print(f"  joint{k + 1} one pulse ({math.degrees(PULSE):.2f} deg): tip moves {np.linalg.norm(pose(tool, q + dq)[:3, 3] - p0) * 1e3:.2f} mm")
    dq = np.array([PULSE, -PULSE, PULSE, -PULSE, 0]) * 2.5
    print(f"  dead band 2-3 pulses on all four, worst sign: {np.linalg.norm(pose(tool, q + dq)[:3, 3] - p0) * 1e3:.1f} mm")
    for sc in (1.01, 1.05):
        p1 = pose(Arm(URDF, tool=(LASER_X, 0.0, LASER_EXIT - 0.08 + SPOT), length_scale=sc), q)[:3, 3]
        print(f"  links {100 * (sc - 1):.0f} % long: tip {np.linalg.norm(p1 - p0) * 1e3:.1f} mm off")


if __name__ == "__main__":
    main()
