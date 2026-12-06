"""Faults and disturbances for the walking evaluations (eval_terrain.py, eval_flat.py), 12/05.

Evaluation only: nothing here is in the training tasks, so the faults marked "held out" below are conditions
no policy was trained on (docs/design/scratch-plan.md 6.7). With none of the variables set nothing changes.

Config (call cfg_faults(cfg) after the script has set its own events, before gym.make):
  RSP_EVAL_ROBUST=1          keep the training disturbances the scripts otherwise switch off: pushes, PD gain
                             randomisation, observation noise. Their ranges come from RSP_PUSH / RSP_GAINS /
                             RSP_MASS through the task's _robust_events (walk_scratch.py)
  RSP_EVAL_FRICTION=lo,hi    floor friction (static lo..hi, dynamic 0.8 x that). held out (training 0.4..1.0)
  RSP_EVAL_EFFORT=2.0        servo torque limit [N m] (2.45 nominal): a low battery. held out
Robot (call env_faults(env.unwrapped) after gym.make): wraps robot.set_joint_position_target, after the action
term's own servo model (delay, ramp, speed cap, pulses):
  RSP_EVAL_OFFSET=deg        a fixed zero offset per robot and joint, uniform +-deg: calibration error. The policy
                             observes the commanded joints (RSP_OBS_CMD=1), so it cannot see it. held out
  RSP_EVAL_DB_LATCH=lo,hi    a holding deadband per robot and joint, lo..hi [rad]: once the target is within the
                             band of the joint, the servo holds where it is (gearbox) until the target moves out of
                             the band. Use with RSP_SERVO_DEADBAND unset. (The training deadband re-targets to the
                             joint every physics step, so inside the band there is no spring at all.) held out
  RSP_EVAL_DEAD=joint:mode   one dead servo, e.g. tibla_LF_joint:freeze (holds the stance angle: no commands
                             reach it, as ID 1 on 11/17) or :limp (no spring, only damping). held out
Checks (12/05, after the other group's robot runs: legs hitting each other, legs bumping the stair, a policy that
"only replays motor values"):
  RSP_EVAL_NO_IMU=1          the policy's IMU inputs are frozen: body rate 0, gravity straight down. Does the
                             policy use the IMU at all (compare with the normal run and with the prior alone)?
  RSP_EVAL_LEGS=1            contact sensors: leg against leg (coxa / femur / tibla of any leg against any other
                             leg link; the training has self collision on, walk_asset.py) and, with a terrain mesh,
                             feet and shins pushed back by the terrain (a riser stub). LegStats counts them.
"""
from __future__ import annotations

import math
import os


def _pair(name):
    v = os.environ.get(name, "")
    return tuple(float(x) for x in v.split(",")) if v else None


def robust() -> bool:
    return os.environ.get("RSP_EVAL_ROBUST", "") == "1"


def _still_rate(env):
    """RSP_EVAL_NO_IMU: the body rate the policy sees (always 0)"""
    import torch
    return torch.zeros(env.num_envs, 3, device=env.device)


def _level_gravity(env):
    """RSP_EVAL_NO_IMU: the gravity direction the policy sees (always straight down)"""
    import torch
    return torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 1)


def cfg_faults(cfg) -> list[str]:
    notes = []
    fr = _pair("RSP_EVAL_FRICTION")
    if fr:
        pm = cfg.events.physics_material
        pm.params["static_friction_range"] = fr
        pm.params["dynamic_friction_range"] = (0.8 * fr[0], 0.8 * fr[1])
        notes.append(f"friction {fr}")
    eff = os.environ.get("RSP_EVAL_EFFORT", "")
    if eff:
        for a in cfg.scene.robot.actuators.values():
            a.effort_limit_sim = float(eff)
        notes.append(f"effort {eff}")
    m = _pair("RSP_MASS")              # the stairs task takes it in training already; the flat one only here
    if m and getattr(cfg.events, "add_base_mass", None) is not None:
        cfg.events.add_base_mass.params["mass_distribution_params"] = m
        notes.append(f"base mass {m} kg")
    if robust():
        notes.append("robust: push/gains/obs noise kept")
    if os.environ.get("RSP_EVAL_NO_IMU", "") == "1":
        pol = cfg.observations.policy
        pol.base_ang_vel.func, pol.base_ang_vel.params, pol.base_ang_vel.noise = _still_rate, {}, None
        pol.projected_gravity.func, pol.projected_gravity.params, pol.projected_gravity.noise = _level_gravity, {}, None
        notes.append("IMU inputs frozen (rate 0, gravity down)")
    return notes


LEG_RE = "{ENV_REGEX_NS}/Robot/(coxa|femur|tibla)_.*"
# Leg-leg contact cannot be read from a filtered contact sensor: PhysX leaves contacts inside one articulation out
# of the filtered matrix (check_leg_sensor.py 12/05: femur_LF and femur_LM pressed on each other with 149 N, the
# matrix said 0; a regex filter also matched one body only). So: the net contact force on each leg link (coxa,
# femur, tibia; the feet end_* are separate bodies) minus its force from the terrain = from the robot itself
# (another leg or the body).


def terrain_prim(cfg) -> str:
    """The terrain's collision prim: a flat plane or the generated mesh (check_leg_sensor.py prints it)."""
    return ("/World/ground/terrain/GroundPlane/CollisionPlane" if cfg.scene.terrain.terrain_type == "plane"
            else "/World/ground/terrain/mesh")


def cfg_legs(cfg, terrain_mesh=None) -> list[str]:
    """RSP_EVAL_LEGS=1: contact sensors on the leg links (net) and, with terrain_mesh, their and the feet's force
    from the terrain."""
    if os.environ.get("RSP_EVAL_LEGS", "") != "1":
        return []
    from isaaclab.sensors import ContactSensorCfg

    cfg.scene.leg_self = ContactSensorCfg(prim_path=LEG_RE, history_length=1)
    if terrain_mesh:
        cfg.scene.leg_terrain = ContactSensorCfg(prim_path=LEG_RE, history_length=1, filter_prim_paths_expr=[terrain_mesh])
        cfg.scene.foot_terrain = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/(tibla|end)_.*", history_length=1,
                                                  filter_prim_paths_expr=[terrain_mesh])
    return ["leg contact sensors"]


class LegStats:
    """Per robot: steps with a leg link pushed by the robot itself (another leg or the body, > 2 N: net contact force
    minus the terrain's), and riser stubs: a foot or shin pushed back (world -x, the walking direction is +x) by
    the terrain by more than 2 N and more than half the vertical force. Events count the steps where it starts.
    Without a terrain sensor (flat script) the whole net force on coxa / femur / tibia counts (on flat ground only
    the feet should touch it)."""

    def __init__(self, u):
        import torch

        s = u.scene.sensors
        self.ls, self.lt, self.ft = s.get("leg_self"), s.get("leg_terrain"), s.get("foot_terrain")
        n, dev = u.num_envs, u.device
        z = lambda dt=torch.float: torch.zeros(n, dtype=dt, device=dev)  # noqa: E731
        self.self_steps, self.self_ev, self.stub_steps, self.stub_ev = z(), z(), z(), z()
        self.self_prev, self.stub_prev = z(torch.bool), z(torch.bool)
        self.on = self.ls is not None
        self.dt = u.step_dt
        self.body_names = self.ls.body_names if self.on else []
        self.body_hits = torch.zeros(len(self.body_names), device=dev)

    def step(self, live):
        if not self.on:
            return
        self.k = getattr(self, "k", 0) + 1
        if self.k * self.dt < 1.0:           # the drop onto the floor after the reset (a shin touches: 15 N once)
            return
        F = self.ls.data.net_forces_w
        if self.lt is not None:
            F = F - self.lt.data.force_matrix_w[:, :, 0, :]
        f = F.norm(dim=-1)                                                  # (N, B)
        hit = live & (f.max(dim=1).values > 2.0)
        self.self_steps += hit.float()
        self.self_ev += (hit & ~self.self_prev).float()
        self.self_prev = hit
        self.body_hits += ((f > 2.0) & live[:, None]).float().sum(dim=0)
        if self.ft is not None:
            G = self.ft.data.force_matrix_w[:, :, 0, :]                      # (N, B, 3)
            st = live & ((G[..., 0] < -2.0) & (G[..., 0].abs() > 0.5 * G[..., 2].abs())).any(dim=1)
            self.stub_steps += st.float()
            self.stub_ev += (st & ~self.stub_prev).float()
            self.stub_prev = st

    def line(self, m, t_live, dt):
        if not self.on:
            return ""
        T = (t_live[m] * dt).clamp(min=1e-3)
        s = (f" legs_touch_robots={(self.self_ev[m] > 0).float().mean().item():.3f} legs_touch_per_min="
             f"{(self.self_ev[m] / T * 60).mean().item():.2f} legs_touch_share={(self.self_steps[m] / t_live[m].clamp(min=1)).mean().item():.4f}")
        if self.ft is not None:
            s += (f" stub_robots={(self.stub_ev[m] > 0).float().mean().item():.3f} stubs_per_robot={self.stub_ev[m].mean().item():.2f} "
                  f"stub_share={(self.stub_steps[m] / t_live[m].clamp(min=1)).mean().item():.4f}")
        return s

    def bodies(self):
        tot = self.body_hits.sum().item()
        if not self.on or tot == 0:
            return "none"
        order = self.body_hits.argsort(descending=True)[:6].tolist()
        return ", ".join(f"{self.body_names[i]} {self.body_hits[i].item() / tot * 100:.0f}%" for i in order if self.body_hits[i] > 0)


def env_faults(u) -> list[str]:
    import torch

    robot = u.scene["robot"]
    dev, N, J = u.device, u.num_envs, robot.num_joints
    off_deg = float(os.environ.get("RSP_EVAL_OFFSET", "0") or 0)
    latch = _pair("RSP_EVAL_DB_LATCH")
    dead = os.environ.get("RSP_EVAL_DEAD", "")
    if not (off_deg > 0 or latch or dead):
        return []
    g = torch.Generator(device=dev)
    g.manual_seed(int(os.environ.get("RSP_EVAL_FAULT_SEED", "11")))
    notes = []
    off = None
    if off_deg > 0:
        off = (torch.rand(N, J, device=dev, generator=g) * 2 - 1) * math.radians(off_deg)
        notes.append(f"zero offsets +-{off_deg} deg")
    db = held = frozen = None
    if latch:
        db = latch[0] + (latch[1] - latch[0]) * torch.rand(N, J, device=dev, generator=g)
        held = torch.zeros(N, J, device=dev)
        frozen = torch.zeros(N, J, dtype=torch.bool, device=dev)
        notes.append(f"holding deadband {latch} rad")
    dj, mode = None, None
    if dead:
        name, mode = dead.split(":")
        dj = robot.joint_names.index(name)
        assert mode in ("freeze", "limp"), mode
        notes.append(f"dead servo {name} ({mode})")
    stance = robot.data.default_joint_pos.clone()
    orig = robot.set_joint_position_target

    def wrapped(target, joint_ids=None, env_ids=None):
        if env_ids is not None:          # not used by the walking action terms
            return orig(target, joint_ids=joint_ids, env_ids=env_ids)
        full = robot.data.joint_pos_target.clone()
        cols = slice(None) if joint_ids is None or isinstance(joint_ids, slice) else joint_ids
        full[:, cols] = target
        pos = robot.data.joint_pos
        if off is not None:
            full = full + off
        if latch:
            in_band = (full - pos).abs() < db
            start = in_band & ~frozen
            held[start] = pos[start]
            frozen[:] = torch.where(frozen, (full - held).abs() <= db, in_band)
            full = torch.where(frozen, held, full)
        if dj is not None:
            full[:, dj] = stance[:, dj] if mode == "freeze" else pos[:, dj]
        return orig(full)

    robot.set_joint_position_target = wrapped

    if latch:                            # a reset puts the joints somewhere new: release the hold
        orig_reset = robot.reset

        def reset(env_ids=None, *a, **k):
            if env_ids is None:
                frozen[:] = False
            else:
                frozen[env_ids] = False
            return orig_reset(env_ids, *a, **k)
        robot.reset = reset
    return notes
