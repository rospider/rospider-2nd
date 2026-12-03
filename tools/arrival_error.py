#!/usr/bin/env python3
"""Where a room run ended relative to a place, in the place's own frame (x along its heading).
  python3 tools/arrival_error.py data/outputs/nav/<name> <x> <y> <yaw deg>      (ROS container: numpy)
Prints "dx,dy,dyaw" [m, m, deg] from the simulator's TRUE final pose (<name>_sim.npz): what
rl/scripts/sim_weld.py --arrive takes, so the arm task starts from where the walk really left the robot.
"""
import math
import sys

import numpy as np

d = np.load(sys.argv[1] + "_sim.npz")
px, py, pyaw = float(sys.argv[2]), float(sys.argv[3]), math.radians(float(sys.argv[4]))
x, y, yaw = d["pos"][-1, 0] + d["start"][0], d["pos"][-1, 1] + d["start"][1], float(d["yaw"][-1])
ex, ey = x - px, y - py
c, s = math.cos(pyaw), math.sin(pyaw)
dyaw = math.degrees(math.atan2(math.sin(yaw - pyaw), math.cos(yaw - pyaw)))
print(f"{c * ex + s * ey:.4f},{-s * ex + c * ey:.4f},{dyaw:.2f}")
