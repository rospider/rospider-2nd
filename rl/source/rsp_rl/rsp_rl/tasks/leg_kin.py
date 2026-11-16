"""Leg kinematics from the URDF, without the simulator: foot positions and the joint change
that moves a foot sideways.

Why (docs/design/v5-plan.md step B, 2026-11-16): the tripod prior in walk_v3 sweeps the coxa by
the commanded vx and wz only. For a sideways command it steps in place, and the residual has
to make all of the sideways motion (63-75 % of the command in v4). The prior needs a sideways
part: each foot moves along the body's y axis by d = -cos(phase) * A_y, as the coxa sweep
moves it along x. For a foot displacement of that size (+-20 mm at 0.08 m/s) the joint change
is taken from the leg's Jacobian in the stance:

    dq_leg = J^-1 [0, d, 0]        J = d(foot position in base_link) / d(coxa, femur, tibia)

so the foot moves in y only, to first order. lateral_coefficients() returns J^-1[:, 1] per
joint [rad per m]. The simulator action (walk_v3) and the robot's runner (policy.json "prior")
use the same numbers.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

LEGS = ("LF", "LM", "LR", "RF", "RM", "RR")
PARTS = ("coxa", "femur", "tibla")


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_rot(axis: np.ndarray, q: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * k @ k


class LegKinematics:
    def __init__(self, urdf: str | Path):
        self.joints = {}
        for j in ET.parse(str(urdf)).getroot().findall("joint"):
            o, a = j.find("origin"), j.find("axis")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            axis = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else np.array([0.0, 0.0, 1.0])
            self.joints[j.get("name")] = (xyz, _rpy(*rpy), axis, j.get("type"))

    def foot(self, leg: str, q: np.ndarray) -> np.ndarray:
        """Foot (end_<leg> origin) in base_link for the joint angles (coxa, femur, tibia)."""
        rot, pos = np.eye(3), np.zeros(3)
        for name, angle in [(f"{p}_{leg}_joint", a) for p, a in zip(PARTS, q)] + [(f"end_{leg}_joint", 0.0)]:
            xyz, r0, axis, kind = self.joints[name]
            pos = pos + rot @ xyz
            rot = rot @ r0
            if kind != "fixed":
                rot = rot @ _axis_rot(axis, angle)
        return pos

    def jacobian(self, leg: str, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        cols = [(self.foot(leg, q + eps * e) - self.foot(leg, q - eps * e)) / (2 * eps) for e in np.eye(3)]
        return np.stack(cols, axis=1)


def lateral_coefficients(urdf: str | Path, stance: dict[str, float]) -> dict[str, float]:
    """Joint change per metre of sideways (+y, left) foot displacement in the stance [rad/m]."""
    kin = LegKinematics(urdf)
    out = {}
    for leg in LEGS:
        q = np.array([stance[f"{p}_{leg}_joint"] for p in PARTS])
        inv = np.linalg.inv(kin.jacobian(leg, q))
        for i, p in enumerate(PARTS):
            out[f"{p}_{leg}_joint"] = float(inv[i, 1])
    return out


if __name__ == "__main__":
    import yaml
    repo = Path(__file__).resolve().parents[5]
    st = yaml.safe_load((repo / "src/rsp_description/config/hardware.yaml").read_text())["stance"]
    u = repo / "src/rsp_description/urdf/rospider_walk.urdf"
    k = LegKinematics(u)
    c = lateral_coefficients(u, st)
    for leg in LEGS:
        q = np.array([st[f"{p}_{leg}_joint"] for p in PARTS])
        f0 = k.foot(leg, q)
        dq = np.array([c[f"{p}_{leg}_joint"] for p in PARTS]) * 0.02
        print(leg, "foot", np.round(f0, 4), "coef rad/m", np.round(dq / 0.02, 2),
              "cond", round(float(np.linalg.cond(k.jacobian(leg, q))), 1),
              "move for +20 mm [mm]", np.round((k.foot(leg, q + dq) - f0) * 1000, 2),
              "for -20 mm", np.round((k.foot(leg, q - dq) - f0) * 1000, 2))
