"""Joint angle [rad] <-> bus-servo pulse, without ROS. The table is a file, not code:
src/rsp_description/config/servos.yaml (ids, directions, zero offsets; its header says where
the values come from and what is still unchecked on the robot).

  pulse = center + offset + direction * angle / rad_per_tick
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import yaml


@dataclass
class ServoMap:
    ticks: int
    center: float
    rad_per_tick: float
    velocity: float                      # rad/s, top speed of the servo
    joints: dict[str, dict]              # joint -> {id, direction, offset}

    @classmethod
    def load(cls, path) -> "ServoMap":
        with open(path) as f:
            d = yaml.safe_load(f)
        joints = {n: {"id": int(j["id"]), "direction": int(j["direction"]), "offset": float(j.get("offset", 0))}
                  for n, j in d["joints"].items()}
        ids = [j["id"] for j in joints.values()]
        if len(set(ids)) != len(ids) or any(j["direction"] not in (-1, 1) for j in joints.values()):
            raise ValueError(f"{path}: servo ids must be unique and directions +1 or -1")
        return cls(int(d["ticks"]), float(d["center"]), math.radians(float(d["range_deg"])) / int(d["ticks"]),
                   float(d["velocity"]), joints)

    @property
    def names(self) -> list[str]:
        return list(self.joints)

    def servo_id(self, joint: str) -> int:
        return self.joints[joint]["id"]

    def rad_to_pulse(self, joint: str, angle: float) -> int:
        j = self.joints[joint]
        p = self.center + j["offset"] + j["direction"] * angle / self.rad_per_tick
        return int(round(min(max(p, 0), self.ticks)))

    def pulse_to_rad(self, joint: str, pulse: float) -> float:
        j = self.joints[joint]
        return j["direction"] * (pulse - self.center - j["offset"]) * self.rad_per_tick

    def angles_from_pulses(self, pulses_by_id: dict[int, float]) -> dict[str, float]:
        """{servo id: pulse} (e.g. tools/jetson/read_servos.py output) -> {joint: rad} for those found."""
        return {n: self.pulse_to_rad(n, pulses_by_id[j["id"]]) for n, j in self.joints.items() if j["id"] in pulses_by_id}

    def offsets_from_pose(self, pulses_by_id: dict[int, float], angles: dict[str, float]) -> dict[str, float]:
        """Zero calibration: the offsets that make the pulses read in a known pose give `angles`."""
        return {n: pulses_by_id[j["id"]] - self.center - j["direction"] * angles[n] / self.rad_per_tick
                for n, j in self.joints.items() if j["id"] in pulses_by_id and n in angles}

    def max_pulse_step(self, rate_hz: float) -> int:
        """Largest pulse change per message at `rate_hz`: what the servo travels in one tick at
        top speed. A step limit sized for another rate cuts the gait (30 pulses at 18 Hz is
        2.28 rad/s, below the tripod prior's femur peak of 3.14)."""
        return int(math.ceil(self.velocity / rate_hz / self.rad_per_tick))


@dataclass
class PulseGuard:
    """Limits on the pulses that leave the servo bridge, without ROS.

    Start: the first output is the pose the robot is in (`current`), and over `start_ticks`
    messages the output moves from that pose to the target (a blend, so a target that is
    already walking is joined smoothly). Without it the first target went out as it was, with a
    move time of one tick: from any pose other than the stance the legs jumped at top speed.
    After the start, and during it, one message changes a servo by at most `step` pulses.
    start_ticks 0 = no start blend, the first target goes out as it is (the old behaviour).
    """
    step: float
    start_ticks: int = 0
    last: np.ndarray | None = None
    origin: np.ndarray | None = None
    n: int = 0

    def apply(self, target, current=None):
        """target: pulses, NaN = keep the last pulse. current: pulses of the pose the robot is
        in, needed until the first output. Returns the pulses to send, or None while it cannot
        start (first target incomplete, or the current pose unknown)."""
        target = np.asarray(target, dtype=float)
        if self.last is None:
            if not np.all(np.isfinite(target)):
                return None
            if self.start_ticks > 0:
                if current is None or not np.all(np.isfinite(current)):
                    return None
                self.origin = np.round(np.asarray(current, dtype=float))
            else:
                self.origin = target.copy()
            self.last = self.origin.copy()
        target = np.where(np.isfinite(target), target, self.last)
        self.n += 1
        if self.n < self.start_ticks:
            target = self.origin + self.n / self.start_ticks * (target - self.origin)
        self.last = np.round(self.last + np.clip(target - self.last, -self.step, self.step))
        return self.last
