"""Command, observation, reward and termination terms for Rsp-Stairs-v1 / Rsp-Flat-v1.

Staying on the 0.60 m wide stair set (support polygon 0.42 m wide, so the feet on one side
reach the edge when the base is about 0.09 m off the centre line) is handled in layers:

  1. CenterlineVelocityCommand: in a fraction of the environments the heading target is
     steered back to the centre line by pure pursuit (target = line heading -
     atan(offset / lookahead)). The policy only sees the resulting yaw-rate command, so it
     learns to turn on command while climbing. On the real robot the same command comes
     from an IMU heading hold (no lateral information) or, when one exists, from an outer
     loop that knows the lateral offset (operator, camera).
  2. The critic sees the signed lateral offset, the heading error and a height scan
     (asymmetric actor-critic), so it can value "near the edge" correctly; the actor does
     not, as the real robot cannot measure them.
  3. Rewards: lateral offset beyond a deadband and sideways world velocity are penalised;
     leaving by more than `limit` ends the episode with the termination penalty.

The centre line runs through the env origin along the line heading, which is the heading
target sampled at resample time (before pursuit changes it).
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi

ROBOT = SceneEntityCfg("robot")


class CenterlineVelocityCommand(UniformVelocityCommand):
    cfg: "CenterlineVelocityCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.line_heading = torch.zeros(self.num_envs, device=self.device)
        self.is_pursuit_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if self.cfg.heading_command:
            self.line_heading[env_ids] = self.heading_target[env_ids]
        r = torch.rand(len(env_ids), device=self.device)
        self.is_pursuit_env[env_ids] = r < self.cfg.pursuit_fraction

    def lateral(self) -> torch.Tensor:
        """Signed sideways offset from the centre line [m], positive to the left."""
        p = self.robot.data.root_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        h = self.line_heading
        return torch.cos(h) * p[:, 1] - torch.sin(h) * p[:, 0]

    def _update_command(self):
        if self.cfg.heading_command and self.cfg.pursuit_fraction > 0.0:
            ids = (self.is_pursuit_env & self.is_heading_env).nonzero(as_tuple=False).flatten()
            corr = torch.atan2(self.lateral()[ids], torch.full_like(ids, self.cfg.lookahead, dtype=torch.float))
            self.heading_target[ids] = self.line_heading[ids] - corr.clamp(-self.cfg.max_correction,
                                                                           self.cfg.max_correction)
        super()._update_command()


@configclass
class CenterlineVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = CenterlineVelocityCommand
    pursuit_fraction: float = 0.0   # share of environments steered back to the centre line
    lookahead: float = 0.5          # [m]
    max_correction: float = 0.35    # largest heading change toward the line [rad]


def _cmd(env, command_name: str) -> CenterlineVelocityCommand:
    return env.command_manager.get_term(command_name)


# ---- observations (critic only) ------------------------------------------------------

def lateral_offset_obs(env, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).lateral().unsqueeze(-1)


def heading_error_obs(env, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    c = _cmd(env, command_name)
    return wrap_to_pi(c.line_heading - env.scene[asset_cfg.name].data.heading_w).unsqueeze(-1)


def foot_contact_obs(env, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    s = env.scene.sensors[sensor_cfg.name]
    return (s.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > threshold).float()


# ---- rewards -----------------------------------------------------------------------------

def progress_along_line(env, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """World speed along the centre line, capped at the forward command [m/s]."""
    c = _cmd(env, command_name)
    v = env.scene[asset_cfg.name].data.root_lin_vel_w
    along = v[:, 0] * torch.cos(c.line_heading) + v[:, 1] * torch.sin(c.line_heading)
    return torch.minimum(along, c.command[:, 0].clamp(min=0.0))


def heading_alignment(env, std: float = 0.25, command_name: str = "base_velocity",
                      asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """exp(-(error to the commanded heading target / std)^2)."""
    c = _cmd(env, command_name)
    err = wrap_to_pi(c.heading_target - env.scene[asset_cfg.name].data.heading_w)
    return torch.exp(-(err / std) ** 2)


def lateral_offset(env, deadband: float = 0.03, command_name: str = "base_velocity") -> torch.Tensor:
    """|offset| beyond the deadband [m] (negative weight)."""
    return (_cmd(env, command_name).lateral().abs() - deadband).clamp(min=0.0)


def lateral_speed(env, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """|world velocity across the centre line| [m/s] (negative weight)."""
    c = _cmd(env, command_name)
    v = env.scene[asset_cfg.name].data.root_lin_vel_w
    return (-v[:, 0] * torch.sin(c.line_heading) + v[:, 1] * torch.cos(c.line_heading)).abs()


def stumble(env, sensor_cfg: SceneEntityCfg, ratio: float = 2.0, min_force: float = 1.0) -> torch.Tensor:
    """Number of bodies pushing mostly sideways (riser faces): |F_xy| > ratio x |F_z|."""
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    fxy, fz = f[..., :2].norm(dim=-1), f[..., 2].abs()
    return ((fxy > ratio * fz) & (fxy > min_force)).float().sum(dim=1)


# ---- terminations ----------------------------------------------------------------------

def off_course(env, limit: float = 0.25, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).lateral().abs() > limit


# ---- climbing measured at the feet --------------------------------------------------------

class climb_feet(ManagerTermBase):
    """New highest mean height of the feet in contact, as a rate [m/s] (positive weight).

    rospider-rl's climb_progress uses the base height. With the official low stance the
    base can rise 0.17 m by straightening the legs, as much as the whole set (0.16 m),
    and the 11/08 v1 round 1 learned exactly that (base 85 -> 250 mm in 0.5 s). The feet in
    contact sit on the terrain, so their height cannot be raised by posture.
    Counted only while at least `min_feet` feet touch; capped at `max_rate`.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._peak = torch.zeros(env.num_envs, device=env.device)
        self._init = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._peak[env_ids] = 0.0
        self._init[env_ids] = False

    def __call__(self, env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg,
                 min_feet: int = 3, max_rate: float = 0.5, threshold: float = 1.0) -> torch.Tensor:
        s = env.scene.sensors[sensor_cfg.name]
        touch = s.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > threshold
        fz = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
        n = touch.sum(dim=1)
        z = (fz * touch).sum(dim=1) / n.clamp(min=1)
        ok = n >= min_feet
        fresh = ~self._init & ok
        self._peak = torch.where(fresh, z, self._peak)
        self._init |= ok
        gain = torch.where(ok & self._init, (z - self._peak).clamp(min=0.0), torch.zeros_like(z))
        self._peak = torch.where(ok, torch.maximum(self._peak, z), self._peak)
        return (gain / env.step_dt).clamp(max=max_rate)


def base_too_high(env, max_height: float, asset_cfg: SceneEntityCfg, feet_cfg: SceneEntityCfg) -> torch.Tensor:
    """Base origin height above the mean foot centre beyond `max_height` [m] (negative weight)."""
    a = env.scene[asset_cfg.name]
    h = a.data.body_pos_w[:, asset_cfg.body_ids, 2].mean(dim=1) - a.data.body_pos_w[:, feet_cfg.body_ids, 2].mean(dim=1)
    return (h - max_height).clamp(min=0.0)


# ---- feet: lifting that moves, support on the feet only --------------------------------------

class foot_clearance_moving(ManagerTermBase):
    """rospider-rl's foot_clearance (lift above the lift-off height, up to `target_height`),
    paid only while the swinging foot moves horizontally (x clamp(speed / v_ref, 0, 1)).

    The original pays for every foot in the air, every step, however long it stays there.
    The 11/09 v1b round 1 policy found that: at the first riser it knelt on the two front
    shins and one rear foot and held the other feet 70-90 mm up for the rest of the episode
    (median base x 0.54 m, 0.14 m past the first riser, for 40 s). A held foot does not move.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = len(cfg.params["sensor_cfg"].body_ids) if cfg.params["sensor_cfg"].body_ids is not None else 6
        self._liftoff = torch.zeros(env.num_envs, n, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._liftoff[env_ids] = 0.0

    def __call__(self, env, command_name: str, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg,
                 target_height: float = 0.07, v_ref: float = 0.15, threshold: float = 1.0) -> torch.Tensor:
        s = env.scene.sensors[sensor_cfg.name]
        contact = s.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > threshold
        a = env.scene[asset_cfg.name]
        foot_z = a.data.body_pos_w[:, asset_cfg.body_ids, 2]
        self._liftoff = torch.where(contact, foot_z, self._liftoff)
        lift = ((foot_z - self._liftoff).clamp(min=0.0) / target_height).clamp(max=1.0)
        moving = (a.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1) / v_ref).clamp(max=1.0)
        rew = torch.where(contact, torch.zeros_like(lift), lift * moving)
        cmd = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
        return rew.mean(dim=1) * (cmd > 0.05)


def off_feet_support(env, sensor_cfg: SceneEntityCfg, body_weight: float = 31.9) -> torch.Tensor:
    """Upward ground force on the listed (non-foot) bodies as a share of body weight
    (negative weight). The 11/09 kneeling posture carried 17-20 N of 32 N on the shins;
    undesired_contacts covered only coxa and femur."""
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    return f.clamp(min=0.0).sum(dim=1) / body_weight


# ---- gait clock -------------------------------------------------------------------------------
#
# With the incremental action (target = current joint angle + 0.116 a) the gait is a cycle
# driven only by the joint state. When a foot is blocked (11/09: the front foot pressed into
# the corner of the first 10 mm riser) the joint state stops changing, so the action stops
# changing, and the whole cycle stalls; every v1 policy stopped at the first riser, with or
# without action noise. A clock input keeps time moving, and the contact schedule tells
# each tripod when to be in the air, so a blocked swing is lifted again on the next cycle.
# On the real robot the clock is a timer started with the gait.

_TRIPOD_A = ("LF", "RM", "LR")
_TRIPOD_MASK: dict = {}


def gait_phase(env, period: float) -> torch.Tensor:
    """Gait phase in [0, 1) from the episode clock."""
    return torch.remainder(env.episode_length_buf.float() * env.step_dt / period, 1.0)


def gait_clock_obs(env, period: float = 0.6) -> torch.Tensor:
    ph = 2.0 * torch.pi * gait_phase(env, period)
    return torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1)


def gait_schedule(env, sensor_cfg: SceneEntityCfg, period: float = 0.6, band: float = 0.1,
                  command_name: str = "base_velocity", threshold: float = 1.0) -> torch.Tensor:
    """Feet whose contact matches the tripod schedule, centred to -1..1 (positive weight).

    Tripod A (LF, RM, LR) stands while sin(2 pi phase) > band and swings while it is below
    -band; tripod B the opposite. Within the switching band any contact state is accepted.
    """
    s = env.scene.sensors[sensor_cfg.name]
    ids = sensor_cfg.body_ids if sensor_cfg.body_ids is not None else list(range(s.num_bodies))
    key = (sensor_cfg.name, tuple(ids))
    if key not in _TRIPOD_MASK:   # body_names is rebuilt from PhysX on every access (3x slower training)
        names = [s.body_names[i] for i in ids]
        _TRIPOD_MASK[key] = torch.tensor([any(n.endswith(t) for t in _TRIPOD_A) for n in names], device=env.device)
    in_a = _TRIPOD_MASK[key]
    contact = s.data.net_forces_w[:, ids, :].norm(dim=-1) > threshold
    sp = torch.sin(2.0 * torch.pi * gait_phase(env, period)).unsqueeze(-1)
    want_stance = torch.where(in_a, sp > 0.0, sp < 0.0)
    match = (contact == want_stance) | (sp.abs() < band)
    cmd = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    # centred: -1 (all wrong) .. +1 (all right). Standing still on one tripod matches half the
    # time and earns 0; contact_number and tripod_antiphase paid it their maximum (11/09 v1e).
    return (2.0 * match.float().mean(dim=1) - 1.0) * (cmd > 0.05)


def base_below_feet(env, minimum_height: float, asset_cfg: SceneEntityCfg, feet_cfg: SceneEntityCfg) -> torch.Tensor:
    """Base origin less than `minimum_height` above the mean foot centre (termination).
    Measured against the feet, not world z, so it works on steps."""
    a = env.scene[asset_cfg.name]
    h = a.data.body_pos_w[:, asset_cfg.body_ids, 2].mean(dim=1) - a.data.body_pos_w[:, feet_cfg.body_ids, 2].mean(dim=1)
    return h < minimum_height
