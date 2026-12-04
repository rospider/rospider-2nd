"""Arm motion without ROS: joint-space moves at a limited speed, and playing a planned pass.

The servo bridge (rsp_policy_runner servo_bridge with servos_arm.yaml) only limits each message
to one tick of the servo's top speed; an arm move must be much slower than that (the arm swings
the camera and the tool; the leg servos' top speed is 3-3.6 rad/s). So every target that reaches
the bridge comes from here, at `max_speed` or the plan's own timing.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def joint_move(q0, q1, max_speed: float, rate: float) -> np.ndarray:
    """(N, n) targets from q0 to q1, all joints arriving together, the farthest at max_speed
    [rad/s], one row per 1/rate s, the last row exactly q1. Smooth start and stop (cosine)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    far = float(np.abs(q1 - q0).max())
    # a cosine profile peaks at pi/2 times its mean speed
    n = max(1, int(math.ceil(far / max_speed * math.pi / 2 * rate)))
    s = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n + 1)[1:])
    return q0 + s[:, None] * (q1 - q0)


def resample(times, Q, rate: float) -> np.ndarray:
    """A timed path (times [s] from 0, Q (N, n)) as one row per 1/rate s (linear in between)."""
    times, Q = np.asarray(times, float), np.asarray(Q, float)
    t = np.arange(0.0, times[-1] + 1e-9, 1.0 / rate)
    out = np.stack([np.interp(t, times, Q[:, k]) for k in range(Q.shape[1])], axis=1)
    if not np.allclose(out[-1], Q[-1]):
        out = np.vstack([out, Q[-1]])
    return out


def lead_index(i: int, k: int, n: int) -> int:
    """Row to send at tick i when targets go out k ticks ahead, in a path of n rows: i + k, held
    at the last row. The bus takes whole pulses and a move time; sending the target `lead` ahead
    with move time `lead` keeps the servo moving instead of jumping one pulse and waiting
    (tools/arm_interp_sim.py)."""
    return min(i + k, n - 1)


def max_speed_of(Q, rate: float) -> float:
    """Fastest joint speed [rad/s] in a path sampled at `rate`."""
    Q = np.asarray(Q, float)
    return float(np.abs(np.diff(Q, axis=0)).max() * rate) if len(Q) > 1 else 0.0


def lattice_pulses(arm, Q, pulse: float, pitch_weight: float = 0.05, joints: int = 4) -> np.ndarray:
    """Whole pulses for each row of Q (N, 5) [rad] such that the TIP is nearest its planned place.
    Rounding each joint on its own puts the tip up to a few millimetres off; of the 2^joints
    floor / ceil combinations of joints 1..`joints` the one with the smallest tip error wins
    (pitch_weight [m per rad] counts the tool's pitch error too). Returns pulses relative to the
    servo centre, i.e. angle / pulse (direction +1, offset 0: servos_arm.yaml). Angles = result * pulse."""
    Q = np.asarray(Q, float)
    out = np.round(Q / pulse)
    combos = np.array(list(itertools.product((0.0, 1.0), repeat=joints)))
    for i, q in enumerate(Q):
        want = arm.pose(q)
        lo = np.floor(q[:joints] / pulse)
        best, best_e = None, math.inf
        for c in combos:
            cand = out[i].copy()
            cand[:joints] = lo + c
            got = arm.pose(cand * pulse)
            e = float(np.linalg.norm(got[:3] - want[:3])) + pitch_weight * abs(got[3] - want[3])
            if e < best_e:
                best, best_e = cand, e
        out[i] = best
    return out
