"""Depth camera -> front height map, and the centre-line command, without ROS.

front height map (v3V policies, policy.json "front_scan"):
  In training a yaw-aligned grid of vertical rays starts at base_link; each cell's value is
  base_link height - terrain height - offset, clipped to +-0.3 m. Here the same value comes
  from depth points: points -> base_link frame (camera mount from TF) -> levelled with the
  IMU roll / pitch (yaw-aligned like the rays) -> per cell the highest point (a ray stops at
  the first surface from above) -> -z - offset. Cells with no point keep their last value
  for `hold_s`, then fall back to 0 (flat); the fraction of unseen cells is reported so the
  camera mount can be checked on the robot.

centre-line command (staying on the set, docs/design/stairs-training.md 4.5 / 9):
  wz = k * wrap(heading_target - yaw), heading_target = line_heading - clip(atan(lat / L),
  +-max_corr). This is the training command (mdp_v1.CenterlineVelocityCommand, heading
  control stiffness 1, |wz| <= 0.5). Without a lateral estimate (lat = None) it is a pure
  IMU heading hold.
"""
from __future__ import annotations

import math

import numpy as np


def rot_rp(roll: float, pitch: float) -> np.ndarray:
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return ry @ rx


class FrontScan:
    def __init__(self, ray_xy: np.ndarray, res: float, offset: float, clip: float = 0.3, hold_s: float = 0.5):
        self.xy = np.asarray(ray_xy, dtype=np.float64)       # (N, 2) cell centres, base frame
        self.res, self.offset, self.clip, self.hold_s = res, offset, clip, hold_s
        self.value = np.zeros(len(self.xy))
        self.seen_t = np.full(len(self.xy), -1e9)
        self.unseen = 1.0
        # regular grid: (ix, iy) -> cell index, so a frame of points is binned without a Python loop
        self.x_min = self.xy[:, 0].min() - res / 2
        self.y_min = self.xy[:, 1].min() - res / 2
        xs, ys = np.unique(np.round(self.xy[:, 0], 6)), np.unique(np.round(self.xy[:, 1], 6))
        self.lut = np.full((len(xs), len(ys)), -1, dtype=int)
        for k, (x, y) in enumerate(self.xy):
            self.lut[int(np.argmin(abs(xs - x))), int(np.argmin(abs(ys - y)))] = k

    def update(self, pts_base: np.ndarray, roll: float, pitch: float, t: float) -> np.ndarray:
        """pts_base: (M, 3) depth points in base_link. Returns the (N,) map."""
        p = pts_base @ rot_rp(roll, pitch).T if pts_base.size else pts_base   # level the body frame
        top = np.full(len(self.xy), -np.inf)
        if p.size:
            ix = np.floor((p[:, 0] - self.x_min) / self.res).astype(int)
            iy = np.floor((p[:, 1] - self.y_min) / self.res).astype(int)
            nx, ny = self.lut.shape
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            k = self.lut[ix[ok], iy[ok]]
            np.maximum.at(top, k, p[ok, 2])
        seen = np.isfinite(top)
        self.value[seen] = np.clip(-top[seen] - self.offset, -self.clip, self.clip)
        self.seen_t[seen] = t
        stale = (t - self.seen_t) > self.hold_s
        self.value[stale] = 0.0
        self.unseen = float(1.0 - seen.mean())
        return self.value.copy()


def centerline_wz(yaw: float, line_heading: float, lat: float | None, lookahead: float = 0.5,
                  max_corr: float = 0.35, k: float = 1.0, wz_max: float = 0.5) -> float:
    target = line_heading
    if lat is not None:
        target -= max(-max_corr, min(max_corr, math.atan2(lat, lookahead)))
    err = math.atan2(math.sin(target - yaw), math.cos(target - yaw))
    return max(-wz_max, min(wz_max, k * err))


def yaw_of(q) -> float:
    """Yaw [rad] of a quaternion (x, y, z, w)."""
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class HeadingHold:
    """IMU heading hold for straight commands (12/16).

    The policies learned to follow a yaw-rate command, and on the stair set the training command held the
    heading: wz = clip(k x heading error, +-wz_max). r1i turns about 0.5 deg/s to the left when nothing holds
    it (eval_flat, docs/design/scratch-plan.md 6.9). Here, while the command asks for motion with no turn,
    the yaw at the moment it started is kept and the turn command is made from the error, as in training.
    A turn command, a stop, or a missing orientation lets go; the next straight command takes a new heading.
    A change of speed or direction without a turn keeps the heading.
    """

    def __init__(self, k: float = 1.0, wz_max: float = 0.3, min_speed: float = 0.01, turn_eps: float = 1e-3):
        self.k, self.wz_max, self.min_speed, self.turn_eps = k, wz_max, min_speed, turn_eps
        self.ref: float | None = None

    def step(self, cmd: np.ndarray, yaw: float | None) -> np.ndarray:
        straight = abs(cmd[2]) < self.turn_eps and math.hypot(cmd[0], cmd[1]) > self.min_speed
        if not straight or yaw is None:
            self.ref = None
            return cmd
        if self.ref is None:
            self.ref = yaw
        out = np.array(cmd, dtype=np.float64)
        out[2] = centerline_wz(yaw, self.ref, None, k=self.k, wz_max=self.wz_max)
        return out


def depth_to_points(depth_m: np.ndarray, fx: float, fy: float, cx: float, cy: float, stride: int = 4,
                    z_min: float = 0.05, z_max: float = 1.5) -> np.ndarray:
    """Depth image (metres, optical frame z forward) -> (M, 3) points in the optical frame."""
    d = depth_m[::stride, ::stride]
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    ok = np.isfinite(d) & (d > z_min) & (d < z_max)
    z = d[ok]
    return np.stack(((u[ok] - cx) * z / fx, (v[ok] - cy) * z / fy, z), axis=1)
