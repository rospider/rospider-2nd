"""Sensor maths without ROS: IMU calibration and frame change, static statistics, rate
statistics, joint velocity from positions, battery state. The nodes only move messages.

Frames follow REP-103 (x forward, y left, z up; base_link on the body). Units are SI.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# ---- rotations -------------------------------------------------------------------------------
def quat_to_R(x, y, z, w) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        raise ValueError("zero quaternion: the message carries no orientation")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """(x, y, z, w), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[k] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
        q = (v[0], v[1], v[2], (R[k, j] - R[j, k]) / s)
    return q if q[3] >= 0 else tuple(-c for c in q)


def roll_pitch(R_world_body: np.ndarray) -> tuple[float, float]:
    return math.atan2(R_world_body[2, 1], R_world_body[2, 2]), -math.asin(max(-1.0, min(1.0, R_world_body[2, 0])))


# ---- IMU -------------------------------------------------------------------------------------
@dataclass
class ImuCalib:
    """corrected gyro = gyro - gyro_bias; corrected accel = accel_matrix @ accel - accel_bias.

    The identity (the default) changes nothing. Values come from a calibration file written by
    `imu_static_calib` (bias, one pose) or from a six-pose calibration (matrix).
    """
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accel_matrix: np.ndarray = field(default_factory=lambda: np.eye(3))
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def from_values(cls, gyro_bias, accel_matrix, accel_bias) -> "ImuCalib":
        return cls(np.asarray(gyro_bias, float).reshape(3), np.asarray(accel_matrix, float).reshape(3, 3),
                   np.asarray(accel_bias, float).reshape(3))

    def apply(self, gyro, accel):
        return np.asarray(gyro, float) - self.gyro_bias, self.accel_matrix @ np.asarray(accel, float) - self.accel_bias


def imu_to_base(R_base_imu: np.ndarray, gyro, accel, R_world_imu: np.ndarray | None):
    """Vectors and orientation of an IMU sample expressed for the base frame.

    R_base_imu turns a vector written in the IMU frame into the base frame (the rotation part of
    the TF base <- imu). The lever arm is ignored: with the IMU 12 mm from the base origin and
    2 rad/s^2 of angular acceleration it is 0.02 m/s^2.
    """
    R_world_base = None if R_world_imu is None else R_world_imu @ R_base_imu.T
    return R_base_imu @ np.asarray(gyro, float), R_base_imu @ np.asarray(accel, float), R_world_base


def imu_static_calibration(gyro: np.ndarray, accel: np.ndarray, gravity: float) -> dict:
    """From samples taken while the robot stands still on a level floor (N x 3 each).

    One pose gives the gyro bias, the noise of both sensors, the accelerometer's scale as one
    number (gravity / |mean accel|) and where gravity points in the sensor frame. It cannot
    separate accelerometer bias from tilt; that needs six poses.
    """
    gyro, accel = np.asarray(gyro, float), np.asarray(accel, float)
    if len(gyro) < 10:
        raise ValueError("too few samples")
    a = accel.mean(axis=0)
    norm = float(np.linalg.norm(a))
    up = a / norm                      # a resting accelerometer reads +g along "up"
    return {
        "samples": int(len(gyro)),
        "gyro_bias": gyro.mean(axis=0).tolist(), "gyro_std": gyro.std(axis=0, ddof=1).tolist(),
        "accel_mean": a.tolist(), "accel_std": accel.std(axis=0, ddof=1).tolist(),
        "accel_norm": norm, "accel_scale": gravity / norm,
        "up_in_sensor": up.tolist(), "tilt_from_sensor_z_deg": math.degrees(math.acos(max(-1.0, min(1.0, up[2])))),
    }


# ---- rates -----------------------------------------------------------------------------------
class RateStats:
    """Rate, jitter and age of one message stream, over the last `window` messages."""

    def __init__(self, window: int = 200):
        self.window = window
        self.t: list[float] = []
        self.age: list[float] = []
        self.count = 0

    def add(self, t_receive: float, t_stamp: float | None = None):
        self.count += 1
        self.t.append(t_receive)
        if t_stamp is not None:
            self.age.append(t_receive - t_stamp)
        del self.t[:-self.window], self.age[:-self.window]

    def summary(self, now: float) -> dict:
        d = np.diff(self.t) if len(self.t) > 1 else np.array([])
        return {
            "count": self.count,
            "hz": float(1.0 / d.mean()) if len(d) and d.mean() > 0 else 0.0,
            "period_std": float(d.std()) if len(d) else 0.0,
            "period_max": float(d.max()) if len(d) else 0.0,
            "age_mean": float(np.mean(self.age)) if self.age else None,
            "silent_for": float(now - self.t[-1]) if self.t else None,
        }


def stream_level(s: dict, expected_hz: float, tolerance: float, timeout: float) -> tuple[int, str]:
    """(0 ok | 1 warn | 2 error | 3 stale, text) in the sense of diagnostic_msgs/DiagnosticStatus."""
    if s["count"] == 0:
        return 3, "no message yet"
    if s["silent_for"] > timeout:
        return 3, f"silent for {s['silent_for']:.2f} s"
    if expected_hz > 0 and s["count"] > 2 and abs(s["hz"] - expected_hz) > tolerance * expected_hz:
        return 1, f"{s['hz']:.1f} Hz, expected {expected_hz:.1f}"
    return 0, f"{s['hz']:.1f} Hz"


# ---- joints ----------------------------------------------------------------------------------
class JointVelocity:
    """Velocity from successive positions, first-order low-pass with cutoff `lowpass_hz` (0 = none)."""

    def __init__(self, lowpass_hz: float = 0.0):
        self.lowpass_hz = lowpass_hz
        self.q = self.t = None
        self.v = None

    def update(self, t: float, q) -> np.ndarray:
        q = np.asarray(q, float)
        if self.q is None or len(q) != len(self.q) or t <= self.t:
            self.q, self.t, self.v = q, t, np.zeros(len(q))
            return self.v
        dt = t - self.t
        raw = (q - self.q) / dt
        a = 1.0 if self.lowpass_hz <= 0 else 1.0 - math.exp(-2 * math.pi * self.lowpass_hz * dt)
        self.v = self.v + a * (raw - self.v)
        self.q, self.t = q, t
        return self.v


# ---- battery ---------------------------------------------------------------------------------
def battery_fraction(voltage: float, empty: float, full: float) -> float:
    """Rough state of charge, linear in voltage between `empty` and `full` (under load it reads low)."""
    return max(0.0, min(1.0, (voltage - empty) / (full - empty)))


# ---- checks of a standing robot (calibration tools) --------------------------------------------
def scan_statistics(ranges: np.ndarray, range_min: float, range_max: float, steady: float = 0.8) -> dict:
    """ranges: scans x beams, the scene and the robot at rest.

    Noise is the standard deviation over time of each beam that returned a valid range in at
    least `steady` of the scans (a beam on an edge jumps between two surfaces; the median over
    the beams keeps those out of the figure).
    """
    r = np.asarray(ranges, float)
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    share = ok.mean(axis=0)
    keep = share >= steady
    rr = np.where(ok, r, np.nan)[:, keep]
    std = np.nanstd(rr, axis=0) if keep.any() else np.array([])
    mean = np.nanmean(rr, axis=0) if keep.any() else np.array([])
    return {
        "scans": int(r.shape[0]), "beams": int(r.shape[1]),
        "valid_share": float(ok.mean()), "steady_beams": int(keep.sum()),
        "range_std_median": float(np.median(std)) if len(std) else None,
        "range_std_p90": float(np.percentile(std, 90)) if len(std) else None,
        "range_seen_min": float(mean.min()) if len(mean) else None,
        "range_seen_max": float(mean.max()) if len(mean) else None,
        "nearest_beam": int(np.flatnonzero(keep)[int(np.argmin(mean))]) if len(mean) else None,
    }


def fov_deg(width: int, height: int, fx: float, fy: float) -> tuple[float, float]:
    return math.degrees(2 * math.atan(width / (2 * fx))), math.degrees(2 * math.atan(height / (2 * fy)))


def depth_statistics(frames: np.ndarray, patch: int = 20) -> dict:
    """frames: n x h x w depth in metres, 0 or NaN = no reading, scene and camera at rest.

    Noise: temporal standard deviation per pixel in the central patch x patch pixels.
    """
    d = np.asarray(frames, float)
    ok = np.isfinite(d) & (d > 0)
    h, w = d.shape[1:]
    c = np.where(ok, d, np.nan)[:, h // 2 - patch // 2:h // 2 + patch // 2, w // 2 - patch // 2:w // 2 + patch // 2]
    seen = np.isfinite(c).mean(axis=0) >= 0.8
    return {
        "frames": int(d.shape[0]), "width": int(w), "height": int(h),
        "valid_share": float(ok.mean()),
        "depth_min": float(d[ok].min()) if ok.any() else None,
        "depth_median": float(np.median(d[ok])) if ok.any() else None,
        "depth_max": float(d[ok].max()) if ok.any() else None,
        "centre_depth": float(np.nanmean(c[:, seen])) if seen.any() else None,
        "centre_std": float(np.median(np.nanstd(c, axis=0)[seen])) if seen.any() else None,
    }
