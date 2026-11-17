"""Policy runner core, without ROS: contract, tripod prior, observation builder, safety.

Everything here reproduces the training side exactly, from policy.json written by
rl/scripts/export_policy.py (v3 / v3V tasks, rl/source/rsp_rl/rsp_rl/tasks/walk_v3.py):

  target = default_joint_pos + prior(phase, command) + scale * action

Observation: the policy group terms in order, each with its own history of length H,
flattened per term oldest first (Isaac Lab ObservationManager with flatten_history_dim).
The history buffers start filled with the first value (Isaac Lab fills the whole history
with the first observation after a reset).

rl/scripts/check_runner_parity.py feeds this module the simulator's state and compares
the result with the simulator's own observation and joint targets.
"""
from __future__ import annotations

import json
import math
import pathlib
from collections import deque
from dataclasses import dataclass, field

import numpy as np

TRIPOD_PHASE = {"LF": 0.0, "RM": 0.0, "LR": 0.0, "RF": math.pi, "LM": math.pi, "RR": math.pi}
SIDE = {"LF": 1.0, "LM": 1.0, "LR": 1.0, "RF": -1.0, "RM": -1.0, "RR": -1.0}
COXA_FORWARD = {"L": -1.0, "R": 1.0}   # walk_v3.py (measured with gait_probe.py)
FEMUR_UP, TIBIA_UP = 1.0, 1.0


@dataclass
class Contract:
    raw: dict
    joint_names: list[str] = field(default_factory=list)
    default_pos: np.ndarray = None
    scale: float = 0.5
    prior: dict = field(default_factory=dict)
    terms: list[dict] = field(default_factory=list)
    history: int = 1
    obs_dim: int = 0
    rate_hz: float = 50.0

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "Contract":
        d = json.loads(pathlib.Path(path).read_text())
        names = d["joint_names"]
        c = cls(raw=d, joint_names=names,
                default_pos=np.array([d["default_joint_pos"][n] for n in names], dtype=np.float64),
                scale=float(d["action"]["scale"]), prior=d.get("prior", {}),
                terms=d["observation"]["terms"], history=int(d["observation"]["history_length"] or 1),
                obs_dim=int(d["obs_dim"]), rate_hz=float(d["policy_rate_hz"]))
        total = sum(int(np.prod(t["dim"])) for t in c.terms)
        if total != c.obs_dim:
            raise ValueError(f"policy.json terms add up to {total}, the network takes {c.obs_dim}")
        return c

    def term_size(self, name: str) -> int:
        """Per-step size of a term (its flattened dim / history)."""
        for t in self.terms:
            if t["name"] == name:
                return int(np.prod(t["dim"])) // max(int(t["history_length"] or 1), 1)
        raise KeyError(name)


class TripodPrior:
    """numpy copy of walk_v3.ResidualTripodAction's prior."""

    def __init__(self, joint_names: list[str], p: dict):
        self.p = p
        self.phase = 0.0
        n = len(joint_names)
        self.leg_phase, self.side, self.fwd = np.zeros(n), np.zeros(n), np.zeros(n)
        self.is_coxa, self.is_femur, self.is_tibia = np.zeros(n), np.zeros(n), np.zeros(n)
        for i, name in enumerate(joint_names):
            part, leg, _ = name.split("_")
            self.leg_phase[i], self.side[i], self.fwd[i] = TRIPOD_PHASE[leg], SIDE[leg], COXA_FORWARD[leg[0]]
            self.is_coxa[i], self.is_femur[i], self.is_tibia[i] = part == "coxa", part == "femur", part == "tibla"
        # sideways part (walk_v3, 11/16): absent or lat_gain 0 in policy.json = the older prior
        self.lat_gain = float(p.get("lat_gain", 0.0))
        self.lat = np.array([p.get("lat_coef", {}).get(name, 0.0) for name in joint_names]) if self.lat_gain > 0 \
            else np.zeros(n)

    def step(self, dt: float, cmd: np.ndarray) -> np.ndarray:
        p = self.p
        vx, vy, wz = float(cmd[0]), float(cmd[1]), float(cmd[2])
        moving = math.hypot(vx, vy) > p["move_threshold"] or abs(wz) > p["move_threshold"]
        if moving:
            self.phase = (self.phase + 2 * math.pi * p["freq_hz"] * dt) % (2 * math.pi)
        theta = self.phase + self.leg_phase
        lift = np.clip(np.sin(theta), 0.0, None) * float(moving)
        speed = np.where(self.side > 0, vx - wz * p["turn_half_width"], vx + wz * p["turn_half_width"])
        amp = np.clip(speed * p["swing_per_mps"], -p["swing_max"], p["swing_max"]) * float(moving)
        swing = -np.cos(theta) * amp * self.fwd
        prior = (self.is_coxa * swing + self.is_femur * FEMUR_UP * p["lift_femur"] * lift
                 + self.is_tibia * TIBIA_UP * p["lift_tibia"] * lift)
        if self.lat_gain > 0:
            a_y = float(np.clip(vy * self.lat_gain * 0.25 / p["freq_hz"], -p["lat_max"], p["lat_max"])) * float(moving)
            prior = prior - np.cos(theta) * a_y * self.lat
        return prior

    def phase_obs(self) -> np.ndarray:
        return np.array([math.sin(self.phase), math.cos(self.phase)])


class ObsBuilder:
    """Per-term history buffers in the contract's order."""

    SOURCES = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel",
               "actions", "gait_phase", "front_scan")

    def __init__(self, c: Contract):
        self.c = c
        for t in c.terms:
            if t["name"] not in self.SOURCES:
                raise ValueError(f"unknown observation term {t['name']} in policy.json")
        self.buf = {t["name"]: deque(maxlen=max(int(t["history_length"] or 1), 1)) for t in c.terms}

    def reset(self):
        for b in self.buf.values():
            b.clear()

    def build(self, values: dict[str, np.ndarray]) -> np.ndarray:
        """values: per-term current value, unscaled and unclipped (scale / clip from the contract)."""
        out = []
        for t in self.c.terms:
            v = np.asarray(values[t["name"]], dtype=np.float64).reshape(-1)
            if t.get("clip"):
                v = np.clip(v, t["clip"][0], t["clip"][1])
            if t.get("scale") is not None:
                v = v * np.asarray(t["scale"])
            b = self.buf[t["name"]]
            if not b:                       # Isaac Lab fills the history with the first value
                for _ in range(b.maxlen):
                    b.append(v.copy())
            else:
                b.append(v.copy())
            out.append(np.concatenate(list(b)))
        obs = np.concatenate(out).astype(np.float32)
        if obs.shape[0] != self.c.obs_dim:
            raise ValueError(f"built {obs.shape[0]} values, the network takes {self.c.obs_dim}")
        return obs


@dataclass
class Safety:
    """Limits applied to the joint targets before they leave the node."""
    lower: np.ndarray
    upper: np.ndarray
    max_step: float                # rad per tick (servo speed x dt)
    lowpass_hz: float = 0.0
    prev: np.ndarray | None = None

    def apply(self, target: np.ndarray, dt: float) -> np.ndarray:
        t = np.clip(target, self.lower, self.upper)
        if self.prev is None:
            self.prev = t.copy()
        if self.lowpass_hz > 0:
            a = dt / (dt + 1.0 / (2 * math.pi * self.lowpass_hz))
            t = self.prev + a * (t - self.prev)
        t = self.prev + np.clip(t - self.prev, -self.max_step, self.max_step)
        self.prev = t.copy()
        return t


def quat_rotate_inverse(q_xyzw, v):
    """Rotate a world vector into the body frame of orientation q (x, y, z, w)."""
    x, y, z, w = q_xyzw
    qv = np.array([x, y, z])
    t = 2.0 * np.cross(qv, v)
    return v - w * t + np.cross(qv, t)


def urdf_joint_limits(urdf_path, names, factor: float = 1.0):
    """(lower, upper) of the named joints from a URDF, shrunk about the middle by `factor`
    (training uses soft_joint_pos_limit_factor 0.95)."""
    import xml.etree.ElementTree as ET
    lim = {j.get("name"): j.find("limit") for j in ET.parse(str(urdf_path)).getroot().findall("joint")}
    lo, hi = [], []
    for n in names:
        if lim.get(n) is None:
            raise KeyError(f"{urdf_path}: joint {n} has no <limit>")
        a, b = float(lim[n].get("lower")), float(lim[n].get("upper"))
        lo.append((a + b) / 2 - (b - a) / 2 * factor)
        hi.append((a + b) / 2 + (b - a) / 2 * factor)
    return np.array(lo), np.array(hi)
