#!/usr/bin/env python3
"""Line following with the arm tip, tried on a servo model (no robot, no physics).

    ./rospider shell "python3 /home/dev/rospider/tools/arm_follow_sim.py"

Paths (base_link frame, on a horizontal surface at height --z): a 200 mm straight line across
the front of the robot, a 200 mm curve, and a straight line pointing away from the robot (as
long as the arm reaches). Each is followed at --speed with
  ideal      servos that go exactly where they are told (only the 0.24 deg ticks)
  servo      the servo model of rsp_arm.follow (deadband 2-3 ticks as play, 80 ms lag)
  +camera    the same, with the sideways error measured at 10 Hz (0.5 mm noise) and corrected
  +5 % long  the real arm 5 % longer than the model the commands are computed with
  +5 %, cam  both
over --seeds draws of the deadbands. Output: a table, and data/outputs/arm_follow/*.npz traces.
The pass mark of docs/design/final-plan.md goal 4 is side RMS <= 5 mm and speed 10 mm/s +-30 %.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rsp_arm"))
from rsp_arm.follow import arc_length, arc_path, choose_pitch, follow, line_path  # noqa: E402
from rsp_arm.kinematics import Arm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", default=str(ROOT / "src/rsp_description/urdf/rospider.urdf"))
ap.add_argument("--z", type=float, default=0.0, help="height of the surface in base_link [m]")
ap.add_argument("--x", type=float, default=0.22, help="distance of the line ahead of base_link [m]")
ap.add_argument("--speed", type=float, default=0.010)
ap.add_argument("--rate", type=float, default=20.0, help="joint command rate [Hz]")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--out", default=str(ROOT / "data/outputs/arm_follow"))
a = ap.parse_args()

arm = Arm(a.urdf)
long_arm = Arm(a.urdf, length_scale=1.05)
paths = {
    "straight 200 across": line_path([a.x, -0.10, a.z], [a.x, 0.10, a.z]),
    "curve 200": arc_path([a.x + 0.15, 0.0, a.z], 0.15, math.pi + 0.667, math.pi - 0.667),
}
for length in (0.20, 0.16, 0.12, 0.10, 0.08):          # the longest line pointing away that is reachable
    p = line_path([a.x - 0.04, 0.0, a.z], [a.x - 0.04 + length, 0.0, a.z])
    if choose_pitch(arm, p[::5]) is not None:
        paths[f"straight {int(length * 1000)} away"] = p
        break
else:
    print("no line pointing away of 80 mm or more is reachable at this height")

cases = [("ideal", dict(deadband=(0.0, 0.0), lag_s=0.02), False),
         ("servo", {}, False),
         ("+camera", dict(camera_hz=10.0), False),
         ("+5 % long", {}, True),
         ("+5 %, cam", dict(camera_hz=10.0), True)]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
print(f"surface z={a.z:+.3f} m, speed {a.speed * 1000:.0f} mm/s, command rate {a.rate:.0f} Hz, {a.seeds} deadband draws; errors in mm (mean over draws / worst draw)")
print(f"{'path':22s} {'pitch':>5s} {'case':10s} {'side rms':>13s} {'side max':>9s} {'height rms':>11s} {'speed mm/s':>11s} {'speed sd':>9s}")
for name, path in paths.items():
    pitch = choose_pitch(arm, path[::5])
    if pitch is None:
        print(f"{name:22s} not reachable")
        continue
    for case, kw, wrong in cases:
        R = [follow(arm, path, pitch, speed=a.speed, rate_hz=a.rate, true_arm=long_arm if wrong else None,
                    rng_seed=s, **kw) for s in range(a.seeds if case != "ideal" else 1)]
        g = lambda k: np.array([r[k] for r in R])  # noqa: E731
        print(f"{name:22s} {math.degrees(pitch):5.0f} {case:10s} {g('side_rms').mean() * 1e3:6.2f} /{g('side_rms').max() * 1e3:5.2f} "
              f"{g('side_max').max() * 1e3:9.2f} {g('height_rms').mean() * 1e3:11.2f} {g('speed_mean').mean() * 1e3:11.2f} {g('speed_std').mean() * 1e3:9.2f}", flush=True)
        r = R[0]
        np.savez(out / f"{name.replace(' ', '_')}__{case.strip('+').replace(' ', '').replace('%', 'pct').replace(',', '_')}.npz",
                 t=r["t"], tip=r["tip"], side=r["side"], height=r["height"], path=path, length=arc_length(path)[-1])
