"""Following a line with the arm tip, and a servo model to try it without the robot (numpy only).

docs/design/final-plan.md 8: the line is a 3D path; it is cut into points a few millimetres
apart, the inverse kinematics is solved point by point from the previous solution, and the
joint targets are sent so that the tip moves at a constant speed. The camera corrects the
sideways error only.

The servo model is what was measured on the leg servos on 2026-11-17
(docs/experiments/2026-11-17-robot-readonly-measurement.md): 1 tick = 0.24 deg, a deadband of
2-3 ticks, a tracking lag of 50-120 ms, top speed 3.0-3.6 rad/s. The arm servos themselves
(HTS-20H, HX-35H, HX-12H) have not been measured; the deadband is modelled as play (the joint
does not move until the target is more than the deadband away, then stays that far behind),
which is the unfavourable reading of it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kinematics import Arm

TICK = math.radians(240.0) / 1000.0


def line_path(start, end, step: float = 0.002) -> np.ndarray:
    start, end = np.asarray(start, float), np.asarray(end, float)
    n = max(2, int(round(np.linalg.norm(end - start) / step)) + 1)
    return start + (end - start) * np.linspace(0.0, 1.0, n)[:, None]


def arc_path(centre, radius: float, a0: float, a1: float, step: float = 0.002) -> np.ndarray:
    """A horizontal arc about `centre` [x, y, z] from angle a0 to a1 [rad]."""
    n = max(2, int(round(abs(a1 - a0) * radius / step)) + 1)
    a = np.linspace(a0, a1, n)
    c = np.asarray(centre, float)
    return np.stack([c[0] + radius * np.cos(a), c[1] + radius * np.sin(a), np.full(n, c[2])], axis=1)


def arc_length(path: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])


def point_at(path: np.ndarray, s_of: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """The point at arc length s and the unit tangent there."""
    i = int(np.clip(np.searchsorted(s_of, s) - 1, 0, len(path) - 2))
    seg = path[i + 1] - path[i]
    L = np.linalg.norm(seg)
    return path[i] + seg * np.clip((s - s_of[i]) / L, 0.0, 1.0), seg / L


def nearest(path: np.ndarray, s_of: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Arc length of the path point nearest to p, that point and the tangent there."""
    seg = path[1:] - path[:-1]
    L2 = (seg ** 2).sum(1)
    t = np.clip(((p - path[:-1]) * seg).sum(1) / L2, 0.0, 1.0)
    c = path[:-1] + seg * t[:, None]
    i = int(np.argmin(((c - p) ** 2).sum(1)))
    return float(s_of[i] + t[i] * math.sqrt(L2[i])), c[i], seg[i] / math.sqrt(L2[i])


def plan(arm: Arm, path: np.ndarray, pitch: float, q0=None, soft_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Joint angles for every path point, each solved from the one before. Returns (Q, ok).
    soft_deg > 0: the tool pitch is free within soft_deg of `pitch` (Arm.ik_soft, no pull toward it); the
    joints move least from point to point and joint2..4 are pulled toward the first point's pose."""
    q = np.array(q0 if q0 is not None else seed(arm, path[0], pitch), float)
    Q, ok = np.zeros((len(path), 5)), np.zeros(len(path), bool)
    rest = None
    for i, p in enumerate(path):
        if soft_deg > 0:
            q, ok[i] = arm.ik_soft(p, pitch, q, rest=rest, w_pitch=0.0, pitch_tol_deg=soft_deg)
            if rest is None and ok[i]:
                rest = q.copy()
        else:
            q, ok[i] = arm.ik(p, pitch, q)
        Q[i] = q
    return Q, ok


def seed(arm: Arm, pos, pitch: float) -> np.ndarray:
    """A start for the first point, from the closed-form solution of the arm seen as a turning
    base and three links in a vertical plane (the URDF's millimetre offsets left out), then
    refined on the full model. joint2..joint4 turn about -y, so bending forward is negative.
    Of the two elbow solutions the one inside the joint limits wins, elbow up first."""
    o = [st[1] for st in arm.steps]                       # origins: joint1..joint5, tip
    sx, sz = o[0][0] + o[1][0], o[0][2] + o[1][2]         # shoulder (joint2) in base_link
    L1, L2, L3 = o[2][2], o[3][2], o[4][2] + o[5][2]
    yaw = math.atan2(pos[1], pos[0] - sx)
    r = math.hypot(pos[0] - sx, pos[1]) - L3 * math.cos(pitch)   # wrist (joint4), in the arm's plane
    z = pos[2] - sz + L3 * math.sin(pitch)
    D = (r * r + z * z - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    best, best_err = np.array([yaw, -0.5, -1.0, -1.0, 0.0]), 1e9
    if abs(D) <= 1.0:
        for b in (math.acos(D), -math.acos(D)):
            a = math.atan2(r, z) - math.atan2(L2 * math.sin(b), L1 + L2 * math.cos(b))
            c = math.pi / 2 + pitch - a - b
            q, ok = arm.ik(pos, pitch, [yaw, -a, -b, -c, 0.0])
            if ok:
                return q
            err = np.abs(arm.pose(q) - np.array([*pos, pitch])).max()
            if err < best_err:
                best, best_err = q, err
    if arm.fixed:      # a joint held (Arm.freeze): the closed form above assumed it free; try a grid of starts,
        tries = []     # and of the solutions keep the one whose pitch is nearest the one asked
        for q3 in np.linspace(-2.0, 2.0, 9):
            for q4 in np.linspace(-2.0, 2.0, 9):
                q, ok = arm.ik(pos, pitch, [yaw, -0.5, q3, q4, 0.0])
                if ok:
                    tries.append((abs(arm.pose(q)[3] - pitch), q))
        if tries:
            return min(tries, key=lambda t: t[0])[1]
    return best


def choose_pitch(arm: Arm, path: np.ndarray, pitches_deg=(90, 80, 70, 60, 50, 40, 30)) -> float | None:
    """The steepest tool pitch [rad] at which the whole path can be reached, or None."""
    for d in pitches_deg:
        _, ok = plan(arm, path, math.radians(d))
        if ok.all():
            return math.radians(d)
    return None


@dataclass
class Servo:
    """Five position servos: target in whole ticks, play of `deadband` ticks, a first-order lag
    `lag_s` and a speed cap `vmax` [rad/s]."""
    deadband: np.ndarray
    lag_s: float = 0.08
    vmax: float = 3.0
    q: np.ndarray = field(default_factory=lambda: np.zeros(5))    # where the joint is
    held: np.ndarray = field(default_factory=lambda: np.zeros(5))  # where the play lets it go

    def reset(self, q) -> None:
        self.q = np.array(q, float)
        self.held = self.q.copy()

    def step(self, target, dt: float) -> np.ndarray:
        t = np.round(np.asarray(target, float) / TICK) * TICK
        d = t - self.held
        db = self.deadband * TICK
        self.held = np.where(np.abs(d) > db, t - np.sign(d) * db, self.held)
        v = np.clip((self.held - self.q) / max(self.lag_s, 1e-6), -self.vmax, self.vmax)
        self.q = self.q + v * dt
        return self.q


def follow(arm: Arm, path: np.ndarray, pitch: float, speed: float = 0.010, rate_hz: float = 20.0,
           true_arm: Arm | None = None, deadband=(2.0, 3.0), lag_s: float = 0.08, camera_hz: float = 0.0,
           camera_noise: float = 0.0005, gain: float = 0.3, rng_seed: int = 0, up=(0.0, 0.0, 1.0)) -> dict:
    """Runs the tip along `path` at `speed` [m/s] through the servo model and measures the result.

    arm       the model the commands are computed with
    true_arm  the arm that actually moves (default: the same model); a different length_scale
              shows what a wrong link length costs
    camera_hz > 0: the sideways error of the tip is measured at that rate (with noise) and the
              commanded path is shifted against it by `gain` of the error each time
    `up` is the normal of the surface the line lies on; "side" is across the line in that
    surface and "height" is along the normal.

    Returns the errors [m] over the run after the first 10 mm: side_rms, side_max, height_rms,
    speed_mean, speed_std [m/s], and the traces (t, tip, side, height).
    """
    rng = np.random.default_rng(rng_seed)
    true_arm = true_arm or arm
    up = np.asarray(up, float)
    s_of = arc_length(path)
    total = float(s_of[-1])
    q = seed(arm, path[0], pitch)
    servo = Servo(deadband=rng.uniform(deadband[0], deadband[1], 5), lag_s=lag_s)
    servo.reset(q)
    dt = 0.002
    hold = max(1, int(round(1.0 / (rate_hz * dt))))
    cam = int(round(1.0 / (camera_hz * dt))) if camera_hz > 0 else 0
    shift = 0.0
    target = q.copy()
    T, TIP, SIDE, HEIGHT, S = [], [], [], [], []
    n = int((total / speed + 1.0) / dt)
    for k in range(n):
        t = k * dt
        if k % hold == 0:
            p, tan = point_at(path, s_of, min(speed * t, total))
            side_dir = np.cross(up, tan)
            q, _ = arm.ik(p + shift * side_dir, pitch, q)
            target = q
        tip, _ = true_arm.fk(servo.step(target, dt))
        if k % 5 == 0 or (cam and k % cam == 0):
            s_near, c, tan = nearest(path, s_of, tip)
            side_dir = np.cross(up, tan)
            e = tip - c
            side, height = float(e @ side_dir), float(e @ up)
            if cam and k % cam == 0:
                shift -= gain * (side + rng.normal(0.0, camera_noise))
            if k % 5 == 0:
                T.append(t); TIP.append(tip); SIDE.append(side); HEIGHT.append(height); S.append(s_near)
    T, SIDE, HEIGHT, S = map(np.array, (T, SIDE, HEIGHT, S))
    m = (T > 0.010 / speed) & (T <= total / speed)   # after the first 10 mm, while the target still moves
    v = np.gradient(S, T)[m]
    return {"side_rms": float(np.sqrt((SIDE[m] ** 2).mean())), "side_max": float(np.abs(SIDE[m]).max()),
            "height_rms": float(np.sqrt((HEIGHT[m] ** 2).mean())), "speed_mean": float(v.mean()),
            "speed_std": float(v.std()), "t": T, "tip": np.array(TIP), "side": SIDE, "height": HEIGHT}
