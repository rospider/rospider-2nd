"""Levelling a 2D lidar scan taken from a body that rolls and pitches while it walks.

Why (docs/design/v5-plan.md F3). The lidar sits on the body, 0.10 m ahead of its centre. On flat
ground the walking policy rolls the body by about 2 deg RMS (measured 11/16), and at 2 deg a
beam from 0.12 m above the floor (body 0.085 m + mount 0.035 m in the simulation) reaches the
floor 3.4 m away: the floor shows up as a wall. The
earlier rule "drop the whole scan above 5 deg of tilt" keeps every one of those scans. A whole
scan is also the wrong unit: within one turn of the lidar (0.1 s) only the beams that point
down the tilt are affected, and the tilt itself changes during the turn.

Per beam, with the roll and pitch at the time that beam was taken:

  1. the hit point in the lidar frame -> body frame (mount) -> gravity-levelled frame,
  2. its height above the floor = levelled z + height of the body above the floor,
  3. below `floor_clear`: the beam hit the floor, drop it,
     above `ceiling` (optional): drop it too,
  4. otherwise its horizontal distance and bearing from the lidar, put into the bin of the output
     scan it falls in (the nearest return wins).

The output scan lies in a frame at the lidar, levelled, with the heading of the body.

Limits, stated so nobody assumes more:
  - "floor" means the plane under the robot. On a ramp or before a step down the floor ahead
    is not that plane; beams that hit it are kept or dropped by their height relative to the
    robot's own floor.
  - The body height is a parameter or comes from the leg odometry; an error of 10 mm moves the
    floor test by 10 mm, so floor_clear must stay well above it.
  - Yaw within one turn of the lidar: with `yaw` (per beam, the body's heading at that beam's time
    minus its heading at the reference time) every beam is turned to the heading at the reference
    time. Why (11/23): slam_toolbox takes a scan as one instant, and at 0.5 rad/s the body turns
    2.9 deg within one turn of the lidar (0.1 s). The measured benefit is in
    docs/design/nav-plan.md 5.2. (A heading error of RMS 5 deg seen on 11/23 was first blamed on
    this skew; its cause was the simulator running slower than the wall clock.)
    The distance walked within one turn (15 mm at 0.15 m/s) is not corrected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


@dataclass
class Levelled:
    ranges: np.ndarray        # per output bin [m], inf where nothing was kept
    origin: np.ndarray        # the lidar in the levelled frame at the body origin (x, y, z above the floor)
    n_in: int                 # beams with a valid range
    n_floor: int              # dropped: hit the floor
    n_ceiling: int            # dropped: above the ceiling limit


def level_scan(ranges, angle_min: float, angle_inc: float, roll, pitch, mount_R: np.ndarray, mount_t: np.ndarray,
               body_height: float, floor_clear: float = 0.04, ceiling: float | None = None,
               range_min: float = 0.02, range_max: float = 12.0, yaw=None) -> Levelled:
    """roll, pitch: body attitude per beam (array as long as ranges) or one value for all [rad].
    yaw: per beam, heading at the beam's time minus heading at the reference time [rad], or None.

    mount_R, mount_t: lidar frame -> body frame. body_height: body origin above the floor [m].
    """
    r = np.asarray(ranges, dtype=float)
    n = r.size
    ang = angle_min + angle_inc * np.arange(n)
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    rr = np.where(ok, r, 0.0)
    p_b = (mount_R @ np.stack([rr * np.cos(ang), rr * np.sin(ang), np.zeros(n)])).T + mount_t      # (n, 3)
    roll = np.broadcast_to(np.asarray(roll, dtype=float), (n,))
    pitch = np.broadcast_to(np.asarray(pitch, dtype=float), (n,))
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)

    def level(v):                                         # Ry(pitch) Rx(roll) v, per beam
        x, y, z = v[..., 0], v[..., 1], v[..., 2]
        return np.stack([cp * x + sp * sr * y + sp * cr * z, cr * y - sr * z, -sp * x + cp * sr * y + cp * cr * z], -1)

    p = level(p_b)
    o = level(np.broadcast_to(mount_t, (n, 3)))            # the lidar itself, per beam
    z = p[:, 2] + body_height
    floor = ok & (z < floor_clear)
    high = ok & (z > ceiling) if ceiling is not None else np.zeros(n, dtype=bool)
    keep = ok & ~floor & ~high
    d = p[keep, :2] - o[keep, :2]
    dist, bearing = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    if yaw is not None:
        bearing = bearing + np.broadcast_to(np.asarray(yaw, dtype=float), (n,))[keep]
    out = np.full(n, np.inf)
    k = np.round((bearing - angle_min) / angle_inc).astype(int)
    if abs(abs(angle_inc) * n - 2 * math.pi) < 1.5 * abs(angle_inc):   # a full turn: bins wrap
        k %= n
    inside = (k >= 0) & (k < n) & (dist >= range_min)
    np.minimum.at(out, k[inside], dist[inside])
    o_mid = o[n // 2]
    return Levelled(out, np.array([o_mid[0], o_mid[1], o_mid[2] + body_height]), int(ok.sum()), int(floor.sum()),
                    int(high.sum()))
