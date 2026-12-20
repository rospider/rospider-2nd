"""Arm forward and inverse kinematics from the URDF (numpy only).

The arm is joint1 (turns about the vertical), joint2..joint4 (bend in one vertical plane) and
joint5 (rolls the gripper). With five joints the tip cannot take every orientation, so the
inverse kinematics controls the tip position and the tool's pitch: how far the tool axis
(link5's z axis, toward the tip) points below the horizontal. joint5 is given, not solved.

Frames: everything is in `base_link`. Tip = `end_effector_link`.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5")


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_rot(a: np.ndarray, q: float) -> np.ndarray:
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * k @ k


class Arm:
    """The chain base_link -> end_effector_link read from a URDF.

    length_scale multiplies every link offset after joint1's origin: a model of an arm whose
    links are longer or shorter than the URDF says (final-plan.md 8: the vendor's IK constants
    and the URDF differ by about 20 %, the real lengths are not measured yet).
    `tool` [m] moves the tip further along the last link's z axis (a rod in the gripper); a
    3-vector moves it by (x, y, z) in the last link's frame (a laser beside the axis: the tip is
    then the laser's spot at the working distance; joint5 must stay at 0).
    `tip` may be a frame on an earlier link, e.g. `depth_cam_frame` on link4: then only fk()
    applies and it reads the first `n` angles of q.
    """

    def __init__(self, urdf: str | Path, tip: str = "end_effector_link", length_scale: float = 1.0,
                 tool=0.0):
        root = ET.parse(str(urdf)).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], tip
        while link != "base_link":
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        self.steps = []  # (R origin, p origin, axis or None)
        self.lower, self.upper = [], []
        names = []
        for j in reversed(chain):
            o = j.find("origin")
            xyz = np.array([float(v) for v in o.get("xyz").split()])
            R = _rpy(*[float(v) for v in o.get("rpy").split()])
            axis = None
            if j.get("type") == "revolute":
                a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
                axis = a / np.linalg.norm(a)
                names.append(j.get("name"))
                lim = j.find("limit")
                self.lower.append(float(lim.get("lower")))
                self.upper.append(float(lim.get("upper")))
            if len(names) > 1 or (names and axis is None):  # every offset after joint1's own origin
                xyz = xyz * length_scale
            self.steps.append((R, xyz, axis))
        if tuple(names) != ARM_JOINTS[:len(names)] or not names:
            raise ValueError(f"expected the first joints of {ARM_JOINTS} between base_link and {tip}, found {names}")
        if np.any(np.asarray(tool, float) != 0.0):  # a rod along the last link's z axis, or (x, y, z) from the tip
            off = np.array([0.0, 0.0, float(tool)]) if np.ndim(tool) == 0 else np.asarray(tool, float)
            self.steps.append((np.eye(3), off, None))
        self.n = len(names)                        # 5 for the tip; 4 for a frame on link4 (the camera)
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)
        self.fixed: dict[int, float] = {}          # joint index -> angle held (freeze())
        self.pitch_tol = math.radians(15.0)        # with a joint held: how far the pitch may miss in ik()

    def freeze(self, k: int, angle: float, pitch_tol_deg: float = 15.0) -> "Arm":
        """Hold joint k (0 = joint1) at `angle` [rad]: a broken servo replaced by a rigid mock-up
        (hardware/arm_servo_mock, 12/10: joint2). ik() then solves the tip POSITION with the other
        three of joint1..joint4; the tool pitch follows from it and only has to land within
        `pitch_tol_deg` of the one asked. The limits of k become [angle, angle], so searches over
        the joint range (weld.view_pose) keep it too. Returns self."""
        self.fixed[k] = float(angle)
        self.lower[k] = self.upper[k] = float(angle)
        self.pitch_tol = math.radians(pitch_tol_deg)
        return self

    def clamp_to_servos(self, servo_file) -> "Arm":
        """Narrow the joint limits to the servos' stored angle limits (servos_arm.yaml `limits`
        [pulses]); the URDF's +-2.09 rad is wider than some servos go. Returns self."""
        import yaml
        with open(servo_file) as f:
            d = yaml.safe_load(f)
        rad = math.radians(float(d["range_deg"])) / int(d["ticks"])
        for k, name in enumerate(ARM_JOINTS[:self.n]):
            j = d["joints"].get(name, {})
            if "limits" not in j:
                continue
            a, b = (int(j.get("direction", 1)) * (p - d["center"] - j.get("offset", 0)) * rad for p in j["limits"])
            self.lower[k], self.upper[k] = max(self.lower[k], min(a, b)), min(self.upper[k], max(a, b))
        return self

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        """q: the five joint angles [rad]. Returns the tip position [m] and its rotation."""
        R, p, i = np.eye(3), np.zeros(3), 0
        for Ro, po, axis in self.steps:
            p = p + R @ po
            R = R @ Ro
            if axis is not None:
                R = R @ _axis_rot(axis, float(q[i]))
                i += 1
        return p, R

    def pose(self, q) -> np.ndarray:
        """[x, y, z, pitch]: tip position and how far the tool axis points below the horizontal [rad]."""
        p, R = self.fk(q)
        return np.array([p[0], p[1], p[2], math.asin(max(-1.0, min(1.0, -R[2, 2])))])

    def ik(self, pos, pitch: float, q0, roll: float = 0.0, iters: int = 60, tol: float = 2e-5):
        """Joint angles that put the tip at `pos` with the tool `pitch` below the horizontal,
        starting from q0 (use the previous solution along a path so the arm stays on one
        branch). joint5 = roll. Returns (q, ok); ok is False when the point was not reached
        within `tol` [m, rad] or a joint is at its limit."""
        q = np.array(q0, dtype=float)
        q[4] = roll
        want = np.array([pos[0], pos[1], pos[2], pitch])
        if self.fixed:
            return self._ik_held(q, want, iters, tol)
        for _ in range(iters):
            err = want - self.pose(q)
            if np.abs(err).max() < tol:
                break
            J = np.zeros((4, 4))
            for k in range(4):
                d = q.copy()
                d[k] += 1e-6
                J[:, k] = (self.pose(d) - self.pose(q)) / 1e-6
            # damped least squares: stays bounded next to the stretched-out arm
            step = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(4), err)
            m = np.abs(step).max()
            if m > 0.3:
                step *= 0.3 / m
            new = np.clip(q[:4] + step, self.lower[:4], self.upper[:4])
            stalled = np.abs(new - q[:4]).max() < 1e-7   # out of reach or held by a limit
            q[:4] = new
            if stalled:
                break
        err = np.abs(want - self.pose(q))
        at_limit = bool(np.any(q[:4] <= self.lower[:4] + 1e-9) or np.any(q[:4] >= self.upper[:4] - 1e-9))
        return q, bool(err.max() < 10 * tol and not at_limit)

    def ik_soft(self, pos, pitch: float, q0, rest=None, pitch_tol_deg: float = 12.0, w_pitch: float = 0.3,
                w_rest=(0.0, 0.2, 1.0, 0.2), roll: float = 0.0, iters: int = 30, tol: float = 2e-5):
        """ik() with the tool pitch soft: the tip POSITION is exact, the pitch only pulled toward `pitch` and kept
        within pitch_tol_deg, and the joints spread the move instead of one branch swinging.

        Why (12/20, 340 mm run): with the pitch held at 40 deg the arm is nearly stretched there; the tip moved
        3 mm along the seam and the elbow (joint3) swung 10-20 deg back and forth (Jacobian condition 100-400,
        1e9 at the end where the elbow went straight). The servos did not follow those swings at the row rate and
        the laser sat 10-18 mm off the seam in blocks of 4-6 rows. With one free degree (the pitch) the solver
        picks, of all poses that put the tip there, the one with the smallest weighted change from q0 plus a pull
        of joint2..4 toward `rest` (the pose at the start of the pass; joint3 weighted most, so the elbow stays
        bent) and of the pitch toward the one asked.

        Each step: minimise |dq|^2 + w_pitch (pitch + jp dq - want)^2 + sum w_rest (q + dq - rest)^2 subject to
        Jp dq = position error (a 7x7 KKT system). Returns (q, ok); ok as ik() plus the pitch within its band.
        Falls back to ik() (pitch held) when it does not converge."""
        if self.fixed:
            return self.ik(pos, pitch, q0, roll, iters=60, tol=tol)
        q = np.array(q0, dtype=float)
        q[4] = roll
        rest = q.copy() if rest is None else np.asarray(rest, float)
        wr = np.asarray(w_rest, float)
        pos = np.asarray(pos, float)
        for _ in range(iters):
            pp = self.pose(q)
            e = pos - pp[:3]
            J = np.zeros((4, 4))
            for k in range(4):
                d = q.copy()
                d[k] += 1e-6
                J[:, k] = (self.pose(d) - pp) / 1e-6
            Jp, jp = J[:3], J[3]
            # minimise 1/2 dq' H dq + g' dq with Jp dq = e
            H = np.eye(4) * (1.0 + 1e-6) + w_pitch * np.outer(jp, jp) + np.diag(wr)
            g = (q[:4] - np.asarray(q0, float)[:4]) + w_pitch * jp * (pp[3] - pitch) + wr * (q[:4] - rest[:4])
            KKT = np.zeros((7, 7))
            KKT[:4, :4], KKT[:4, 4:], KKT[4:, :4] = H, Jp.T, Jp
            try:
                dq = np.linalg.solve(KKT, np.concatenate([-g, e]))[:4]
            except np.linalg.LinAlgError:
                break
            m = np.abs(dq).max()
            if m > 0.2:
                dq *= 0.2 / m
            new = np.clip(q[:4] + dq, self.lower[:4], self.upper[:4])
            done = np.abs(new - q[:4]).max() < 1e-7
            q[:4] = new
            if done and np.abs(e).max() < tol:
                break
        pp = self.pose(q)
        at_limit = bool(np.any(q[:4] <= self.lower[:4] + 1e-9) or np.any(q[:4] >= self.upper[:4] - 1e-9))
        ok = (np.abs(pos - pp[:3]).max() < 10 * tol and abs(pp[3] - pitch) <= math.radians(pitch_tol_deg)
              and not at_limit)
        if not ok:
            return self.ik(pos, pitch, q0, roll)
        return q, True

    def _ik_held(self, q, want, iters: int, tol: float):
        """ik() with joints held (freeze()): the free ones of joint1..joint4 solve the position only."""
        free = [k for k in range(4) if k not in self.fixed]
        for k, a in self.fixed.items():
            q[k] = a
        lo, hi = self.lower[free], self.upper[free]
        for _ in range(iters):
            err = want[:3] - self.fk(q)[0]
            if np.abs(err).max() < tol:
                break
            p0 = self.fk(q)[0]
            J = np.zeros((3, len(free)))
            for c, k in enumerate(free):
                d = q.copy()
                d[k] += 1e-6
                J[:, c] = (self.fk(d)[0] - p0) / 1e-6
            step = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), err)
            m = np.abs(step).max()
            if m > 0.3:
                step *= 0.3 / m
            new = np.clip(q[free] + step, lo, hi)
            stalled = np.abs(new - q[free]).max() < 1e-7
            q[free] = new
            if stalled:
                break
        pose = self.pose(q)
        at_limit = bool(np.any(q[free] <= lo + 1e-9) or np.any(q[free] >= hi - 1e-9))
        ok = np.abs(want[:3] - pose[:3]).max() < 10 * tol and abs(want[3] - pose[3]) <= self.pitch_tol and not at_limit
        return q, bool(ok)
