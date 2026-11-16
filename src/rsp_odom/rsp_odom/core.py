"""Leg odometry core, without ROS: body velocity from the feet that stand on the ground.

Why (docs/design/v5-plan.md F1, research_notes/hexapod-rl-sensor-fusion/sensor_fusion.md 2):
the earlier plan took odometry as "commanded velocity x a factor". That ignores what the
walking policy actually does (v4 walks backward at 55 % and sideways at 63-75 % of the command)
and any slipping. The robot has no foot contact sensors and no torque reading, so the public
legged estimators (Pronto, invariant EKF, Cerberus) do not apply. What it has: joint positions
read back from the servos, an IMU, and the gait phase of the policy runner.

Method: a foot that stands does not move in the world. Over a short segment [a, b] inside one
stance, in the gravity-levelled body frame (z up, x along the body's heading),

    p_i(a) = Rz(yaw_b - yaw_a) p_i(b) + t_ab        t_ab = body displacement, in frame a

for every stance foot i. Yaw comes from the gyro (the legs are never used for yaw), so only
t_ab is unknown: the weighted mean over the stance feet. Velocity = t_ab / (t_b - t_a).

Displacement over a segment instead of a difference per tick: one servo count (0.24 deg) is
about 1 mm at the foot. At 18 Hz a per-tick difference has about 25 mm/s of noise per foot; a
0.2 s segment has about 7 mm/s (computed, not yet measured on the robot).

Which feet stand: the tripod that the runner's gait phase puts on the ground (walk_v3: a leg
swings while sin(phase + leg phase) > 0), without the first and last part of the stance, times
a weight from the foot height (a foot well above the lowest three is not standing). While the
gait clock is stopped all six feet count.

Joint readings can be older than one tick (the bus reads the servos in turn). JointTrack keeps
the last two samples of every joint with their own read times and interpolates to one common
time; LegOdometry is then run at that time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kinematics import LEGS, PARTS, LegKinematics

TRIPOD_PHASE = {"LF": 0.0, "RM": 0.0, "LR": 0.0, "RF": math.pi, "LM": math.pi, "RR": math.pi}   # walk_v3


def rot_level(roll: float, pitch: float) -> np.ndarray:
    """Body frame -> gravity-levelled frame with the same heading (Ry(pitch) Rx(roll))."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([[cp, sp * sr, sp * cr], [0.0, cr, -sr], [-sp, cp * sr, cp * cr]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class JointTrack:
    """Last two samples per joint, each with its own read time; interpolates to a common time."""

    def __init__(self, n: int, max_age: float = 0.25):
        self.t = np.full((2, n), -np.inf)
        self.q = np.zeros((2, n))
        self.max_age = max_age

    def push(self, idx, q, t) -> None:
        idx = np.atleast_1d(idx)
        t = np.broadcast_to(np.asarray(t, dtype=float), idx.shape)
        new = t > self.t[1, idx]                      # a repeated read of the same sample adds nothing
        i = idx[new]
        self.t[0, i], self.q[0, i] = self.t[1, i], self.q[1, i]
        self.t[1, i], self.q[1, i] = t[new], np.asarray(q, dtype=float)[new]

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Joint positions at time t and which of them are usable (two samples, newest not too old).
        Between the two samples it interpolates; after the newest it extrapolates at most one interval."""
        ok = np.isfinite(self.t[0]) & (t - self.t[1] <= self.max_age)
        with np.errstate(invalid="ignore"):
            dt = np.where(ok, self.t[1] - self.t[0], 1.0)
        a = np.clip((t - self.t[0]) / np.maximum(dt, 1e-6), 0.0, 2.0)
        return np.where(ok, self.q[0] + a * (self.q[1] - self.q[0]), self.q[1]), ok


@dataclass
class Measurement:
    stamp: float                 # middle of the segment
    v: np.ndarray                # body velocity in the levelled body frame at the stamp [m/s] (x, y, z)
    cov: np.ndarray              # variance of v (x, y, z)
    feet: int                    # stance feet used
    spread: float                # RMS disagreement between the feet [m]
    dt: float


@dataclass
class _Sample:
    t: float
    p: np.ndarray                # (6, 3) feet in the levelled frame
    yaw: float
    w: np.ndarray                # (6,) stance weight
    static: bool


@dataclass
class LegOdometry:
    kin: LegKinematics
    segment_s: float = 0.2       # length of one displacement segment
    trim: float = 0.04           # share of the stance left out at each end (touch-down, lift-off)
    min_segment_s: float = 0.10  # a shorter rest of a stance is not used
    sigma_h: float = 0.015       # std of the foot-height weight: height above the lowest three feet [m]
    sigma_floor: float = 0.02    # velocity noise floor [m/s], to be fitted to recordings
    outlier_m: float = 0.008     # a foot this far from the others' displacement is left out [m]
    min_feet: int = 2
    yaw: float = 0.0
    _t: float | None = None
    _start: _Sample | None = None
    _prev: _Sample | None = None
    _phase: float | None = None
    _still: int = 0
    height: float = 0.0          # body height change accumulated from the feet [m]
    hist: list = field(default_factory=list)

    def _weights(self, p: np.ndarray, phase: float, static: bool, valid: np.ndarray) -> np.ndarray:
        if static:
            w = np.ones(6)
        else:
            w = np.zeros(6)
            for i, leg in enumerate(LEGS):
                th = (phase + TRIPOD_PHASE[leg]) % (2 * math.pi)
                u = (th - math.pi) / math.pi            # 0..1 through the stance (sin < 0)
                w[i] = 1.0 if self.trim <= u <= 1.0 - self.trim else 0.0
        z = p[:, 2]
        ground = np.median(np.sort(z)[:3])
        w = w * np.exp(-0.5 * ((z - ground) / self.sigma_h) ** 2)
        return w * valid

    def update(self, t: float, q: np.ndarray, valid: np.ndarray, roll: float, pitch: float, gyro_b: np.ndarray,
               phase: float) -> Measurement | None:
        """q: 18 joint positions in kinematics order (LEGS x PARTS) at time t; valid: 18 flags;
        gyro_b: angular velocity in the body frame [rad/s]; phase: the runner's gait phase [rad]."""
        r = rot_level(roll, pitch)
        if self._t is not None:
            self.yaw += float((r @ gyro_b)[2]) * (t - self._t)
        self._t = t
        # the gait clock stops when no motion is commanded: then all six feet stand
        moved = self._phase is None or abs(math.remainder(phase - self._phase, 2 * math.pi)) > 1e-4
        self._phase = phase
        self._still = 0 if moved else self._still + 1
        static = self._still >= 2
        p = np.stack([r @ self.kin.foot(leg, q[3 * i:3 * i + 3]) for i, leg in enumerate(LEGS)])
        leg_ok = valid.reshape(6, 3).all(axis=1).astype(float)
        cur = _Sample(t, p, self.yaw, self._weights(p, phase, static, leg_ok), static)
        s, prev = self._start, self._prev
        self._prev = cur
        if s is None or s.static != static or (np.minimum(s.w, cur.w) > 0.05).sum() < self.min_feet:
            # the stance changed. Close the segment at the last sample that still belonged to it:
            # the feet do not move at a constant speed through the stance (the prior sweeps them
            # as -cos), so leaving the ends of the stance out would bias the velocity upward
            # (measured 11/16: +22 % with 12 % trimmed at each end and the velocity held in between).
            m = None
            if s is not None and prev is not None and prev.t - s.t >= self.min_segment_s:
                m = self._solve(s, prev)
            self._start = cur if (cur.w > 0.05).sum() >= self.min_feet else None
            return m
        if t - s.t < self.segment_s - 1e-6:
            return None
        m = self._solve(s, cur)
        self._start = cur
        return m

    def _solve(self, a: _Sample, b: _Sample) -> Measurement | None:
        w = np.minimum(a.w, b.w)
        d = a.p - b.p @ rot_z(b.yaw - a.yaw).T          # per-foot estimate of t_ab, in frame a
        use = w > 0.05
        t_ab = (w[use, None] * d[use]).sum(0) / w[use].sum()
        if use.sum() >= 3:                               # one foot slipping or mis-timed: leave it out
            e = np.linalg.norm(d[:, :2] - t_ab[:2], axis=1)
            worst = int(np.argmax(np.where(use, e, -1.0)))
            if e[worst] > self.outlier_m:
                use[worst] = False
                t_ab = (w[use, None] * d[use]).sum(0) / w[use].sum()
        if use.sum() < self.min_feet:
            return None
        dt = b.t - a.t
        n_eff = w[use].sum() ** 2 / (w[use] ** 2).sum()
        spread = math.sqrt(float((w[use, None] * (d[use] - t_ab) ** 2).sum() / w[use].sum()))
        v = rot_z(-(b.yaw - a.yaw) / 2) @ (t_ab / dt)       # frame a -> the heading at the middle of the segment
        var = self.sigma_floor ** 2 + (spread / dt) ** 2 / n_eff
        self.height += float(t_ab[2])
        return Measurement((a.t + b.t) / 2, v, np.array([var, var, var]), int(use.sum()), spread, dt)
