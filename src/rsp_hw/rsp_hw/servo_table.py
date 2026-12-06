"""Servo id <-> joint name, angle <-> pulse, pulse limits, from our servo tables (rsp_description config
servos.yaml, servos_arm.yaml; the same formula as rsp_policy_runner servo_map.py):

  pulse = center + offset + direction * angle / (range_deg / ticks, in rad)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import yaml


@dataclass
class _Joint:
    name: str
    sid: int
    direction: int
    offset: float
    center: float
    rad_per_tick: float
    lo: float
    hi: float


class ServoTable:
    def __init__(self, joints: list[_Joint]):
        self.by_id = {}
        for j in joints:
            if j.sid in self.by_id:
                raise ValueError(f"servo id {j.sid} twice ({self.by_id[j.sid].name}, {j.name})")
            self.by_id[j.sid] = j

    @classmethod
    def load(cls, paths: list[str], extra: list[str] = ()) -> "ServoTable":
        joints = []
        for path in paths:
            with open(path) as f:
                d = yaml.safe_load(f)
            ticks, center = int(d["ticks"]), float(d["center"])
            rpt = math.radians(float(d["range_deg"])) / ticks
            for name, j in d["joints"].items():
                lo, hi = j.get("limits", [0, ticks])
                if int(j["direction"]) not in (-1, 1):
                    raise ValueError(f"{path}: {name} direction must be +1 or -1")
                joints.append(_Joint(name, int(j["id"]), int(j["direction"]), float(j.get("offset", 0)), center, rpt,
                                     float(lo), float(hi)))
        for e in extra:
            if not e:
                continue
            name, sid = e.split(":")
            joints.append(_Joint(name.strip(), int(sid), 1, 0.0, 500.0, math.radians(240.0) / 1000, 0.0, 1000.0))
        return cls(joints)

    def ids(self) -> list[int]:
        return sorted(self.by_id)

    def known(self, sid: int) -> bool:
        return sid in self.by_id

    def name(self, sid: int) -> str:
        return self.by_id[sid].name

    def center(self, sid: int) -> int:
        j = self.by_id[sid]
        return int(round(j.center + j.offset))

    def clamp(self, sid: int, pulse: float) -> float:
        j = self.by_id[sid]
        return min(max(pulse, j.lo), j.hi)

    def rad_to_pulse(self, sid: int, angle: float) -> float:
        j = self.by_id[sid]
        return j.center + j.offset + j.direction * angle / j.rad_per_tick

    def pulse_to_rad(self, sid: int, pulse: float) -> float:
        j = self.by_id[sid]
        return j.direction * (float(pulse) - j.center - j.offset) * j.rad_per_tick

    def describe(self) -> str:
        return f"{len(self.by_id)} ids {self.ids()[0]}..{self.ids()[-1]}" if self.by_id else "none"
