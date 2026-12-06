"""Dashboard calculations without ROS (tested in test/test_core.py).

The motor map. The bus servos of the robot cannot report their torque or load: the vendor driver
reads position, voltage and temperature only (ros_robot_controller GetBusServoState). So on the
robot the map shows, per servo, the temperature and voltage (polled slowly, one servo at a time,
because the reads share the serial bus with the walking commands) and a LOAD ESTIMATE: how far the
servo is from where it was told to be (target - read position). A servo held against a load lags
its target; free, it is within a few pulses (2026-11-17 measurement: within 6 pulses standing).
In the simulator the physics gives the joint torque itself (sim_bridge puts it in joint_states.effort).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

LEGS = ("LF", "LM", "LR", "RF", "RM", "RR")
PARTS = ("coxa", "femur", "tibla")
LEG_JOINTS = [f"{p}_{leg}_joint" for leg in LEGS for p in PARTS]
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5"]


@dataclass
class Servo:
    name: str
    id: int
    direction: int
    offset: int
    center: int = 500
    rad_per_pulse: float = math.radians(240.0) / 1000


class ServoTable:
    """servos.yaml / servos_arm.yaml (rsp_description/config): pulse <-> radian per joint. Each servo keeps
    the scale of its own table (legs and arm happen to be the same: 1000 pulses over 240 deg)."""

    def __init__(self, tables: list[dict]):
        self.by_name: dict[str, Servo] = {}
        for t in tables:
            if not t:
                continue
            rpp = math.radians(float(t.get("range_deg", 240.0))) / int(t.get("ticks", 1000))
            center = int(t.get("center", 500))
            for name, j in (t.get("joints") or {}).items():
                self.by_name[name] = Servo(name, int(j["id"]), int(j.get("direction", 1)), int(j.get("offset", 0)),
                                           center, rpp)
        self.by_id = {s.id: s for s in self.by_name.values()}

    def rad(self, name: str, pulse: float) -> float:
        s = self.by_name[name]
        return s.direction * (pulse - s.center - s.offset) * s.rad_per_pulse

    def pulse(self, name: str, rad: float) -> float:
        s = self.by_name[name]
        return s.center + s.offset + rad / (s.direction * s.rad_per_pulse)


def load_level(err_rad: float | None = None, torque: float | None = None, stall: float | None = None) -> float | None:
    """0..1 for the map's colour: |torque| / stall torque (simulator), else |target - read| / 0.1 rad
    (about 24 pulses, four times the 6 pulses seen standing free on the robot)."""
    if torque is not None and stall:
        return min(1.0, abs(torque) / stall)
    if err_rad is not None:
        return min(1.0, abs(err_rad) / 0.1)
    return None


def temp_level(temp_c: float | None, hot: float = 70.0) -> float | None:
    """0 below 35 C, 1 at `hot`; the vendor's default limit is 85 C"""
    if temp_c is None:
        return None
    return max(0.0, min(1.0, (temp_c - 35.0) / (hot - 35.0)))


def downsample_scan(ranges, angle_min: float, angle_increment: float, n: int = 180, max_range: float = 12.0):
    """[(angle, range)] with at most n points: the nearest valid return in each of n equal sectors"""
    out = []
    m = len(ranges)
    if m == 0:
        return out
    step = max(1, m // n)
    for i in range(0, m, step):
        best = None
        for k in range(i, min(m, i + step)):
            r = ranges[k]
            if r is not None and math.isfinite(r) and 0.02 < r < max_range and (best is None or r < best[1]):
                best = (angle_min + k * angle_increment, r)
        if best is not None:
            out.append((round(best[0], 4), round(best[1], 3)))
    return out


def rpy_from_quat(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def clamp_cmd(vx: float, vy: float, wz: float, limits=(-0.10, 0.18, 0.08, 0.5)) -> tuple[float, float, float]:
    """the policy's trained range (cmd_gate limits)"""
    lo, hi, ly, lw = limits
    f = lambda v: 0.0 if not math.isfinite(v) else v  # noqa: E731
    return (min(max(f(vx), lo), hi), min(max(f(vy), -ly), ly), min(max(f(wz), -lw), lw))


def depth_view(d_m, near: float = 0.25, far: float = 3.0):
    """Depth [m] (0 or not finite = no reading) -> (BGR picture, stats) for the page (12/06).

    Colour: near = red, far = blue (OpenCV turbo, reversed), no reading = dark grey; clipped to near..far.
    stats: centre_m = median of the readings in the middle 10 % x 10 % of the picture (what the camera points
    at), nearest_m = 2nd percentile of all readings (a single bad pixel does not count), valid_pct.
    """
    import cv2
    import numpy as np
    d = np.asarray(d_m, dtype=np.float32)
    ok = np.isfinite(d) & (d > 0)
    t = np.clip((np.where(ok, d, far) - near) / max(far - near, 1e-6), 0.0, 1.0)
    img = cv2.applyColorMap((255 * (1.0 - t)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~ok] = (38, 38, 38)
    h, w = d.shape
    c = d[int(h * 0.45):int(h * 0.55) + 1, int(w * 0.45):int(w * 0.55) + 1]
    cok = c[np.isfinite(c) & (c > 0)]
    stats = {"centre_m": round(float(np.median(cok)), 3) if cok.size else None,
             "nearest_m": round(float(np.percentile(d[ok], 2)), 3) if ok.any() else None,
             "valid_pct": round(100.0 * float(ok.mean()), 1)}
    return img, stats
