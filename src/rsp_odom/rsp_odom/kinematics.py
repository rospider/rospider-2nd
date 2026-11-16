"""Leg forward kinematics from the URDF (numpy only).

Same code as rl/source/rsp_rl/rsp_rl/tasks/leg_kin.py (the training side is not a ROS package
and cannot be imported here); test/test_core.py checks that the two give the same feet.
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
