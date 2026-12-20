"""Rsp-Scratch-v1: walking learned from scratch, with no joint-space gait prior (flat ground first).

Why (user request 2026-11-16; docs/design/scratch-plan.md; sources in
docs/research/scratch-rl/sources.md): every policy since v3 is a residual on a hand-made tripod
gait. This task is the comparison: the policy sets all 18 joint targets itself,
target = stance + RSP_ACT_SCALE [0.5] * a. Two arms:

  RSP_CLOCK=1 [default]  "clock": a 1 Hz tripod clock (sin, cos) in the observation and rewards on
                         the contact schedule it implies (Walk These Ways, Siekmann 2021; hexasim
                         does this on a hexapod). The clock says when a tripod should be in the air,
                         not how any joint moves.
  RSP_CLOCK=0            "pure": no clock, no schedule rewards. legged_gym / Isaac Lab style.
  RSP_CLOCK=2            "sync" (user request 11/17): no clock in the observation and no fixed step
                         period. The tripod pattern is asked for indirectly, as Isaac Lab's Spot
                         task does: feet of one tripod should share their air / contact times and
                         the two tripods should alternate, at whatever period the policy picks.
                         Replaces the three [clock] terms with the four [sync] terms below.

What v1 and v2 did and this task does not (each paid a robot that stood still, or cut exploration):
  - no reward that a still robot earns under a motion command: no alive bonus, no foot clearance
    term that is 1 for feet at rest (v2), no joint position penalty toward the stance (v2);
  - no action smoothness norm at -1 (Spot; about -6 /s at noise std 1.0 against a task maximum
    of 10 /s; v2's noise std collapsed to 0.04). Squared action rate at -0.01 instead (legged_gym);
  - tracking kernels as wide as the command, not wider: Isaac Lab's std 0.5 pays 91 % for standing
    under 0.15 m/s; here a standing robot earns 5-14 % of the tracking terms;
  - air time paid for every motion command, turning included (Isaac Lab pays only above 0.1 m/s),
    against a 0.2 s threshold (Isaac Lab's 0.5 s is this robot's whole swing).

Rewards (weight per second; [clock] = clock arm only). "moving" = a motion command is present.
  progress        +2    velocity along the command / commanded speed, clipped to +-1 (yaw rate for a
                        pure turn). A slope everywhere, where the exp kernels are flat (SpiderPi's
                        dominant progress term; hexasim's L1 term).
  track_lin       +3    exp(-|v_xy error| / 0.05)                       (Spot kernel, v5 std)
  track_yaw       +1.5  exp(-|wz error| / 0.3)
  avg_velocity    +4    exp(-|command - velocity averaged over 0.5 s| / 0.03)   (v5: pays the right
  avg_yaw         +2    exp(-|command - yaw rate averaged over 0.5 s| / 0.1)     mean, not steadiness)
  air_time        +1    sum over touchdowns of (min(air time, 0.6) - 0.2), while moving (legged_gym)
  swing_force     -4    [clock] mean over feet that should swing of 1 - exp(-F^2 / 30)   (WTW; a
                        tripod carries about 11 N per foot)
  stance_speed    -4    [clock] mean over feet that should stand of 1 - exp(-|v|^2 / 0.02)  (WTW);
                        with no motion command all six feet should stand
  swing_height    +1.5  [clock] mean over feet that should swing of exp(-((z - z_touchdown - h sin)/0.01)^2),
                        h = RSP_CLEAR_H [0.04 m] (hexasim); 0 while not moving
  gait_sync       +3    [sync] Spot GaitReward on the two tripods (walk_v2.TripodGaitReward): product
                        of exp terms on air / contact time differences; about 0 for a robot that stands
  air_lift        +1.5  [sync] mean over feet in the air of min(lift above lift-off / h, 1) x
                        min(foot speed / 0.15, 1), h = RSP_CLEAR_H; 0 for a foot at rest or held up
  foot_slip       -2    [sync] Spot: sum over feet in contact of their horizontal speed
  stance_long     -2    [sync] mean over feet of how long past 0.8 s the foot has stood, capped at
                        0.5 s more, while a motion is commanded: the pressure against standing that
                        swing_force gives the clock arm (the pure arm stood still under backward
                        commands). 0.2 s air (air_time) to 0.8 s stance leaves the period free
                        between about 0.5 and 1.6 s. Weights of the [sync] terms are first guesses.
  air_time_variance -1  Spot: all six legs take equal steps
  off_feet_support -5   ground force on coxa, femur, tibia as a share of body weight (v2)
  base_low        -5    how far the body is below 70 % of its standing height above the feet
  lin_vel_z -2, ang_vel_xy -0.5, flat_orientation -2.5       (Isaac Lab Go2 flat; ang_vel_xy x10)
  action_rate -0.05, joint_acc -2.5e-7, joint_limits -1      (legged_gym, Go2; action_rate x5)
  torque          -0.04 sum of squared torque, x5 while standing (v5's term)
                        Run A (11/17) used the Go2 values (torque -2e-4, action_rate -0.01, ang_vel_xy
                        -0.05) unscaled: it walked at 111-116 % of the command with a torque RMS of
                        2.3 N.m (limit 2.45; v5 0.8), roll/pitch rate 85 deg/s (v5 12-20) and fell
                        over when told to stand. Go2's torques are about 8 times larger, so its
                        squared-torque weight is about 66 times too small here.
  stand_pose      -0.5  sum |joint - stance| while no motion is commanded (RSP_STAND_W; stage 3 uses
                        -2: at -0.5 the clock arm stood tilted 3.6 deg, 0.18 rad off the stance)

Commands: RSP_SCR_VX [0.06,0.22], RSP_SCR_VY [0,0], RSP_SCR_WZ [-0.3,0.3], 10 % standing, resampled
every 5 s. Forward first (legged_gym and Walk These Ways widen the command range as tracking
improves); the second stage continues the checkpoint with the full range.
Terminations: time-out and tilt over 60 deg only. Not v2's "body too low": see __post_init__. No
termination penalty (ShauryaSen: -200 on termination and ANYmal rewards learned to stand).
Not taken: clipping the total reward at 0 (legged_gym only_positive_rewards) - Isaac Lab's reward
manager has no switch for it; mirror augmentation; annealing the clock out (decide after stage 1).
"""
from __future__ import annotations

import math
import os

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp import rewards as spot

from . import mdp_v1
from .walk_asset import BASE_ABOVE_FEET
from .walk_v2 import BASE, FEET, RspFlatV2EnvCfg, TripodGaitReward
from .walk_v3 import (TRIPOD_PHASE, ResidualTripodActionCfg, _apply_body_clearance, _apply_front_scan, _f,
                      gait_phase_obs)
from .walk_v5 import RspMixedV5EnvCfg, avg_velocity_tracking, avg_yaw_tracking, joint_torque_sq

LEGS = ("LF", "LM", "LR", "RF", "RM", "RR")
MOVE = 0.03          # a command below this (m/s and rad/s) is "stand", as in the action term


def _range(name: str, default: str) -> tuple[float, float]:
    import os
    lo, hi = (float(v) for v in (os.environ.get(name) or default).split(","))
    return lo, hi


def _moving(env, command_name: str = "base_velocity") -> torch.Tensor:
    c = env.command_manager.get_command(command_name)
    return (c[:, :2].norm(dim=1) > MOVE) | (c[:, 2].abs() > MOVE)


def progress(env, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Velocity along the command as a share of the commanded speed, clipped to +-1."""
    a = env.scene[asset_cfg.name].data
    c = env.command_manager.get_command(command_name)
    speed = c[:, :2].norm(dim=1)
    lin = (a.root_lin_vel_b[:, :2] * c[:, :2]).sum(dim=1) / speed.square().clamp(min=1e-6)
    yaw = a.root_ang_vel_b[:, 2] * c[:, 2] / c[:, 2].square().clamp(min=1e-6)
    r = torch.where(speed > MOVE, lin, torch.where(c[:, 2].abs() > MOVE, yaw, torch.zeros_like(lin)))
    return r.clamp(-1.0, 1.0)


def track_abs_exp(env, std: float, yaw: bool = False, command_name: str = "base_velocity",
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    a = env.scene[asset_cfg.name].data
    c = env.command_manager.get_command(command_name)
    err = (c[:, 2] - a.root_ang_vel_b[:, 2]).abs() if yaw else (c[:, :2] - a.root_lin_vel_b[:, :2]).norm(dim=1)
    return torch.exp(-err / std)


def air_time(env, sensor_cfg: SceneEntityCfg, threshold: float, cap: float,
             command_name: str = "base_velocity") -> torch.Tensor:
    """legged_gym feet_air_time, paid for any motion command; the cap stops a leg held in the air."""
    s = env.scene.sensors[sensor_cfg.name]
    first = s.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    t = s.data.last_air_time[:, sensor_cfg.body_ids].clamp(max=cap)
    return ((t - threshold) * first).sum(dim=1) * _moving(env, command_name)


class clock_feet(ManagerTermBase):
    """Contact schedule terms from the tripod clock of the action term (params: part).

    A foot should swing while sin(clock + its tripod's offset) > 0 and a motion is commanded.
      swing_force   mean over swinging feet of 1 - exp(-F^2 / scale)
      stance_speed  mean over standing feet of 1 - exp(-|v|^2 / scale)
      swing_height  mean over swinging feet of exp(-((z - z at last contact - height sin)/scale)^2);
                    with at_least only a foot below the target loses reward
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.s = env.scene.sensors["contact_forces"]
        self.a = env.scene["robot"]
        self.si = [self.s.find_bodies(f"end_{n}")[0][0] for n in LEGS]
        self.ai = [self.a.find_bodies(f"end_{n}")[0][0] for n in LEGS]
        self.offset = torch.tensor([TRIPOD_PHASE[n] for n in LEGS], device=env.device)
        self.ref = torch.zeros(env.num_envs, 6, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.ref[ids] = self.a.data.body_pos_w[ids][:, self.ai, 2]

    def __call__(self, env, part: str, scale: float, height: float = 0.0, contact: float = 1.0,
                 at_least: bool = False) -> torch.Tensor:
        sin = torch.sin(env.action_manager.get_term("joint_pos").phase[:, None] + self.offset[None, :])
        swing = (sin > 0) & _moving(env)[:, None]
        force = self.s.data.net_forces_w[:, self.si, :].norm(dim=-1)
        if part == "swing_force":
            return ((1 - torch.exp(-force.square() / scale)) * swing).sum(dim=1) / 6
        if part == "stance_speed":
            v2 = self.a.data.body_lin_vel_w[:, self.ai, :].square().sum(dim=-1)
            return ((1 - torch.exp(-v2 / scale)) * ~swing).sum(dim=1) / 6
        z = self.a.data.body_pos_w[:, self.ai, 2]
        self.ref = torch.where(force > contact, z, self.ref)
        err = (z - self.ref - height * sin.clamp(min=0.0)) / scale
        if at_least:                      # a foot above the target is as good as on it (stepping up)
            err = err.clamp(max=0.0)
        return (torch.exp(-err.square()) * swing).sum(dim=1) / 6


class air_lift(ManagerTermBase):
    """Lift of the feet in the air above where each left the ground, up to `height`, paid only
    while the foot moves horizontally and a motion is commanded (no clock: any foot, any time)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.s = env.scene.sensors["contact_forces"]
        self.a = env.scene["robot"]
        self.si = [self.s.find_bodies(f"end_{n}")[0][0] for n in LEGS]
        self.ai = [self.a.find_bodies(f"end_{n}")[0][0] for n in LEGS]
        self.ref = torch.zeros(env.num_envs, 6, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.ref[ids] = self.a.data.body_pos_w[ids][:, self.ai, 2]

    def __call__(self, env, height: float, v_ref: float = 0.15, contact: float = 1.0) -> torch.Tensor:
        touch = self.s.data.net_forces_w[:, self.si, :].norm(dim=-1) > contact
        z = self.a.data.body_pos_w[:, self.ai, 2]
        self.ref = torch.where(touch, z, self.ref)
        lift = ((z - self.ref) / height).clamp(0.0, 1.0)
        speed = (self.a.data.body_lin_vel_w[:, self.ai, :2].norm(dim=-1) / v_ref).clamp(max=1.0)
        return (lift * speed * ~touch).sum(dim=1) / 6 * _moving(env)


def riser_hit(env, sensor_cfg: SceneEntityCfg, ratio: float = 2.0, min_force: float = 1.0, push: float = 2.0,
              command_name: str = "base_velocity") -> torch.Tensor:
    """12/13 (user: the stair gait bumps into the steps; pay more when a leg meets a riser and the body is
    not pushed back). Negative weight. 1 while any listed body (feet, shins, thighs) presses on a
    vertical face, i.e. its horizontal contact force is above min_force and above ratio x its vertical
    force (outside any friction cone, so a foot pushing on a tread does not count), times
    1 + push x the share of the commanded speed lost (0 when the body keeps its speed, 1 when it
    stops, up to 2 when it is pushed backward). So: no contact > contact without losing speed >
    contact and pushed back. off_feet_support counts only upward forces, so a shin against a riser
    was not penalised before."""
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    fxy, fz = f[..., :2].norm(dim=-1), f[..., 2].abs()
    hit = ((fxy > min_force) & (fxy > ratio * fz)).any(dim=1)
    c = env.command_manager.get_command(command_name)[:, :2]
    speed = c.norm(dim=1)
    along = (env.scene["robot"].data.root_lin_vel_b[:, :2] * c).sum(dim=1) / speed.clamp(min=1e-6)
    lost = ((speed - along) / speed.clamp(min=1e-6)).clamp(0.0, 2.0) * (speed > MOVE)
    return hit.float() * (1.0 + push * lost)


def set_edge_x(tread: float = 0.30, landing: float = 0.60, layers: int = 4, size: float = 4.0) -> list[float]:
    """x of the stair-set step edges relative to the tile origin (third_party rospider_rl.terrains.
    rospider_set_stairs: a pyramid of `layers` boxes in the middle of the tile, the start
    (size - total) / 4 before its foot). Defaults: up 0.4 0.7 1.0 1.3, down 1.9 2.2 2.5 2.8."""
    total = landing + 2.0 * tread * (layers - 1)
    c = (size - total) / 4.0 + total / 2.0
    half = [landing / 2.0 + tread * i for i in range(layers)]
    return sorted([c - h for h in half] + [c + h for h in half])


def edge_near(x: torch.Tensor, edges, band: float) -> torch.Tensor:
    """x relative to the tile origin, any shape. True on the upper tread within band of a set edge."""
    e = torch.tensor(edges, device=x.device, dtype=x.dtype)
    side = torch.ones_like(e)
    side[len(edges) // 2:] = -1.0                 # down edges: the upper tread is before the edge
    d = (x.unsqueeze(-1) - e) * side
    return ((d > -0.005) & (d < band)).any(dim=-1)


def foot_on_edge(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, band: float = 0.02,
                 half_width: float = 1.0, edges: tuple = (), command_name: str = "base_velocity") -> torch.Tensor:
    """12/14 (user: a foot that misses its step or slips is what costs points on the stairs). Negative
    weight. On the stair-set columns only: the number of feet in contact (force > 1 N) whose centre is
    on the upper tread within `band` of its edge (or up to 5 mm past it), i.e. standing on the nosing
    or half off it, where a foot rolls off. A foot at the bottom of a riser does not count. The set's
    edges are fixed in x (set_edge_x: the first half go up, the second half go down), so this needs
    no height scan. First measured on r1h (12/14): 13.7 % of landings on 56 mm within 2.5 cm of an
    edge on either side, the share a random placement gives."""
    cmd = env.command_manager.get_term(command_name)
    on_set = getattr(cmd, "is_set_env", None)
    if on_set is None or not on_set.any():
        return torch.zeros(env.num_envs, device=env.device)
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    touch = f.norm(dim=-1) > 1.0
    p = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, :2] - env.scene.env_origins[:, None, :2]
    near = edge_near(p[..., 0], edges, band) & (p[..., 1].abs() < half_width)
    return (near & touch).float().sum(dim=1) * on_set.float()


def foot_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, min_force: float = 1.0) -> torch.Tensor:
    """12/14: sum over feet in contact of their horizontal speed [m/s] (a foot that slides on a tread
    or along a nosing). Negative weight. clock_feet's stance_speed punishes foot speed in the clock's
    stance phase, not on actual contact."""
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    v = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    return (v * (f.norm(dim=-1) > min_force).float()).sum(dim=1)


class heading_keep(ManagerTermBase):
    """12/16 r1l: heading lost while told to go straight. Negative weight.

    r1i turned about 0.5 deg/s to the left when told to walk straight without a heading hold (12/16,
    eval_flat): 3 deg and 6 cm per metre, which the robot shows because nothing holds the heading
    there. The yaw-rate terms barely see it (avg_yaw keeps 92 % at that error) and on the stair set
    the heading hold of the command corrects it for the policy. This term remembers the yaw at the
    moment a straight command starts (motion commanded, yaw rate exactly 0: the flat columns'
    forward, backward and sideways commands and the backward part of the set plan; not the heading
    hold, whose yaw rate is computed) and returns ((yaw - that yaw) / std)^2, capped at `cap`.
    The error grows with time, so a slow constant turn costs more the longer it goes on.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self.ref = torch.zeros(n, device=env.device)
        self.prev = torch.zeros(n, 3, device=env.device)
        self.active = torch.zeros(n, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.active[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, std: float, cap: float, command_name: str = "base_velocity",
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        cmd = env.command_manager.get_command(command_name)
        yaw = env.scene[asset_cfg.name].data.heading_w
        straight = (cmd[:, 2] == 0.0) & (cmd[:, :2].norm(dim=1) > 0.02)
        new = straight & (~self.active | ((cmd - self.prev).abs().amax(dim=1) > 1e-6))
        self.ref = torch.where(new, yaw, self.ref)
        self.active = straight
        self.prev = cmd.clone()
        d = yaw - self.ref
        err = torch.atan2(torch.sin(d), torch.cos(d))
        return torch.where(straight, (err / std).square().clamp(max=cap), torch.zeros_like(err))


def stance_long(env, sensor_cfg: SceneEntityCfg, after: float, span: float,
                command_name: str = "base_velocity") -> torch.Tensor:
    """Mean over feet of (contact time - after) / span, clipped to 0..1, while a motion is commanded."""
    con = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
    return ((con - after) / span).clamp(0.0, 1.0).mean(dim=1) * _moving(env, command_name)


def _sync_rewards(r):
    """RSP_CLOCK=2: the clock terms out, the indirect tripod terms in."""
    feet = SceneEntityCfg("contact_forces", body_names=FEET)
    r.swing_force = r.stance_speed = r.swing_height = None
    r.gait_sync = RewTerm(func=TripodGaitReward, weight=_f("RSP_SYNC_W", 3.0), params={
        "std": 0.1, "max_err": 0.2, "velocity_threshold": 0.05,
        "asset_cfg": SceneEntityCfg("robot"), "sensor_cfg": SceneEntityCfg("contact_forces")})
    r.air_lift = RewTerm(func=air_lift, weight=1.5, params={"height": _f("RSP_CLEAR_H", 0.04)})
    r.foot_slip = RewTerm(func=spot.foot_slip_penalty, weight=-2.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FEET), "sensor_cfg": feet, "threshold": 1.0})
    r.stance_long = RewTerm(func=stance_long, weight=_f("RSP_STANCE_W", -2.0), params={
        "sensor_cfg": feet, "after": 0.8, "span": 0.5})


def _height_on_stance(env, asset_cfg: SceneEntityCfg, feet_cfg: SceneEntityCfg) -> torch.Tensor:
    """Body above the mean of its three lowest feet. v2's check uses all six: with one tripod lifted
    4 cm the mean foot is 2 cm higher and a body at its full height reads 2 cm low."""
    a = env.scene[asset_cfg.name]
    feet = a.data.body_pos_w[:, feet_cfg.body_ids, 2].sort(dim=1).values[:, :3].mean(dim=1)
    return a.data.body_pos_w[:, asset_cfg.body_ids, 2].mean(dim=1) - feet


def base_low(env, minimum_height: float, asset_cfg: SceneEntityCfg, feet_cfg: SceneEntityCfg) -> torch.Tensor:
    """How far the body is below `minimum_height` above its stance feet, as a share of it."""
    return (minimum_height - _height_on_stance(env, asset_cfg, feet_cfg)).clamp(min=0.0) / minimum_height


class climb_gain(ManagerTermBase):
    """Height gained, as a rate [m/s]: how far the mean of the three lowest feet rose above its
    highest value so far in this episode. Summed over an episode (x weight) it is the height
    climbed, so standing in front of a riser earns nothing and stepping up and down in place
    earns once (house stairs, 11/22: the policy stood in front of risers of 12 cm and more).
    The three lowest feet: a lifted tripod does not count. One step pays at most `cap` m."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.top = torch.full((env.num_envs,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        self.top[slice(None) if env_ids is None else env_ids] = float("nan")

    def __call__(self, env, feet_cfg: SceneEntityCfg, cap: float = 0.03) -> torch.Tensor:
        a = env.scene[feet_cfg.name]
        h = a.data.body_pos_w[:, feet_cfg.body_ids, 2].sort(dim=1).values[:, :3].mean(dim=1)
        top = torch.where(torch.isnan(self.top), h, self.top)
        gain = (h - top).clamp(min=0.0, max=cap)
        self.top = torch.maximum(top, h)
        return gain / env.step_dt


def over_tilt(env, limit: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Body tilt beyond `limit` [rad]. Stairs of 18 cm on a 28 cm tread slope 33 deg, so the body
    has to tilt that much; past about 40 deg it goes over backwards (q5, 11/22: 65 deg at 18 cm)."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    return (torch.acos((-g[:, 2]).clamp(-1.0, 1.0)) - limit).clamp(min=0.0)


def stand_pose(env, asset_cfg: SceneEntityCfg, command_name: str = "base_velocity") -> torch.Tensor:
    return mdp.joint_deviation_l1(env, asset_cfg) * ~_moving(env, command_name)


@configclass
class RewardsCfg:
    progress = RewTerm(func=progress, weight=2.0)
    track_lin = RewTerm(func=track_abs_exp, weight=3.0, params={"std": 0.05})
    track_yaw = RewTerm(func=track_abs_exp, weight=1.5, params={"std": 0.3, "yaw": True})
    avg_velocity = RewTerm(func=avg_velocity_tracking, weight=4.0, params={"std": 0.03, "tau": 0.5})
    avg_yaw = RewTerm(func=avg_yaw_tracking, weight=2.0, params={"std": 0.1, "tau": 0.5})
    air_time = RewTerm(func=air_time, weight=1.0, params={
        "threshold": 0.2, "cap": 0.6, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    swing_force = RewTerm(func=clock_feet, weight=-4.0, params={"part": "swing_force", "scale": 30.0})
    stance_speed = RewTerm(func=clock_feet, weight=-4.0, params={"part": "stance_speed", "scale": 0.02})
    swing_height = RewTerm(func=clock_feet, weight=1.5, params={
        "part": "swing_height", "scale": 0.01, "height": _f("RSP_CLEAR_H", 0.04)})
    air_time_variance = RewTerm(func=spot.air_time_variance_penalty, weight=-1.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    off_feet_support = RewTerm(func=mdp_v1.off_feet_support, weight=-5.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names="coxa_.*|femur_.*|tibla_.*")})
    base_low = RewTerm(func=base_low, weight=-5.0, params={
        "minimum_height": 0.7 * BASE_ABOVE_FEET, "asset_cfg": SceneEntityCfg("robot", body_names=BASE),
        "feet_cfg": SceneEntityCfg("robot", body_names=FEET)})
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.5)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    torque = RewTerm(func=joint_torque_sq, weight=-0.04, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*_joint"), "stand_scale": 5.0})
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    stand_pose = RewTerm(func=stand_pose, weight=_f("RSP_STAND_W", -0.5), params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*_joint")})


class commanded_joints(ManagerTermBase):
    """Joint observation taken from the commanded targets instead of the measured joints
    (params: vel = False for position relative to the stance, True for its rate of change).

    The real robot's joint_states are the commanded positions: no vendor node reads the servos
    (docs/design/sensors.md). A policy that sees measured joints in training can feel a foot
    being stopped by a step as a joint that lags its target; with commanded values that signal
    is gone. RSP_OBS_CMD=1 swaps the two joint terms, to measure how much a policy depends on it.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev = None

    def reset(self, env_ids=None):
        if self.prev is not None:
            self.prev[env_ids if env_ids is not None else slice(None)] = 0.0

    def __call__(self, env, vel: bool = False) -> torch.Tensor:
        term = env.action_manager.get_term("joint_pos")
        a = env.scene["robot"]
        # term.sent, not processed_actions: the target before the action delay, and the stance
        # after a reset (11/17: processed_actions is the delayed target and is stale after a
        # reset, which the runner on the robot never sees; check_runner_parity.py --joints command)
        rel = term.sent - a.data.default_joint_pos[:, term._joint_ids]
        if not vel:
            return rel
        if self.prev is None:
            self.prev = rel.clone()
        out = (rel - self.prev) / env.step_dt
        self.prev = rel.clone()
        return out


def _commanded_joint_obs(cfg):
    if _f("RSP_OBS_CMD", 0.0) > 0:
        cfg.observations.policy.joint_pos.func = commanded_joints
        cfg.observations.policy.joint_pos.params = {"vel": False}
        cfg.observations.policy.joint_vel.func = commanded_joints
        cfg.observations.policy.joint_vel.params = {"vel": True}


def _scratch_action(cfg):
    """The v3 action term with every part of the prior at 0: it keeps the servo ramp, the action
    delay and the clock, and adds nothing to the target."""
    cfg.actions.joint_pos = ResidualTripodActionCfg(
        asset_name="robot", joint_names=[".*_joint"], scale=_f("RSP_ACT_SCALE", 0.5), use_default_offset=True,
        lift_femur=0.0, lift_tibia=0.0, swing_per_mps=0.0, lat_gain=0.0)


@configclass
class RspScratchV1EnvCfg(RspFlatV2EnvCfg):
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        _scratch_action(self)
        _commanded_joint_obs(self)
        arm = int(_f("RSP_CLOCK", 1.0))
        if arm == 1:
            self.observations.policy.gait_phase = ObsTerm(func=gait_phase_obs)
            self.observations.critic.gait_phase = ObsTerm(func=gait_phase_obs)
        elif arm == 2:
            _sync_rewards(self.rewards)
        else:
            self.rewards.swing_force = self.rewards.stance_speed = self.rewards.swing_height = None
        # No termination on a low body (run B, 11/17): with penalties at their right size a robot
        # standing under a motion command earns less than 0 per step, so ending the episode at
        # once paid more than living (episodes of 4 steps, all ended on base_too_low, noise std
        # 0.05). legged_gym avoids this by clipping the total reward at 0; Isaac Lab's reward
        # manager cannot, so the exit is closed instead: a robot on its belly stays there and pays
        # base_low and off_feet_support until the time-out.
        self.terminations.base_too_low = None
        c = self.commands.base_velocity
        c.resampling_time_range = (5.0, 5.0)
        c.ranges.lin_vel_x = _range("RSP_SCR_VX", "0.06,0.22")
        c.ranges.lin_vel_y = _range("RSP_SCR_VY", "0,0")
        c.ranges.ang_vel_z = _range("RSP_SCR_WZ", "-0.3,0.3")


@configclass
class RspScratchV1EnvCfg_PLAY(RspScratchV1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None


# ---- v2: the servo as measured on the robot (docs/design/scratch-plan.md section 8) ---------------
#
# Rsp-Scratch-v2 is the clock arm of v1 with the settings of its stage 3 fixed as defaults, plus
# what the robot showed on 2026-11-17 (servo tests and two policy runs on the stand):
#   RSP_SERVO_VEL   3.0,3.6  servo speed [rad/s], drawn per episode (v1: 5.82, the data sheet)
#   RSP_ACT_DELAY   2        target 0..2 policy ticks late (v1: 0..1); the servos followed 50-120 ms late
#   RSP_OBS_CMD     1        joint observation = commanded targets, which is all the robot has
#   RSP_DECIMATION 11, RSP_SERVO_RAMP 1, all-direction commands, stand pose weight -2: as v1 stage 3
# Each is only a default: the same variable in the environment overrides it, so a later
# measurement (speed under load, another battery voltage) needs no code change. The walking
# speed itself stays a command: the policy is trained over RSP_SCR_VX / VY / WZ and the robot is
# sent any speed inside that range on cmd_vel.
V2_DEFAULTS = {
    "RSP_DECIMATION": "11", "RSP_SERVO_RAMP": "1", "RSP_ACT_DELAY": "2", "RSP_SERVO_VEL": "3.0,3.6",
    "RSP_OBS_CMD": "1", "RSP_CLOCK": "1",
    "RSP_SCR_VX": "-0.10,0.22", "RSP_SCR_VY": "-0.08,0.08", "RSP_SCR_WZ": "-0.6,0.6",
}


@configclass
class RspScratchV2EnvCfg(RspScratchV1EnvCfg):
    def __post_init__(self):
        import os
        for k, v in V2_DEFAULTS.items():
            if not os.environ.get(k):
                os.environ[k] = v
        super().__post_init__()
        self.rewards.stand_pose.weight = _f("RSP_STAND_W", -2.0)
        # RSP_FLAT_W (11/18): a2, a3 and b1 walk with 3-4.5 deg RMS roll (clock_3 1.3) and the
        # term earns only -0.012 per episode at -2.5, so tilting costs nothing. Default unchanged.
        self.rewards.flat_orientation.weight = _f("RSP_FLAT_W", -2.5)


@configclass
class RspScratchV2EnvCfg_PLAY(RspScratchV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None


# ---- stairs and rough ground (docs/design/scratch-plan.md section 6) ---------------------------
#
# Rsp-ScratchMixed-v1 is Rsp-Mixed-v5's world (terrain mix, commands by terrain kind, front height
# map from the depth camera, curriculum, staying on the stair set) with this file's action and
# rewards. The policy observation is the flat task's (clock arm) followed by the front map, so a
# flat checkpoint continues after rl/scripts/expand_obs.py has added the map inputs with zero
# weights; the critic observation is unchanged.
#
# Rewards: RewardsCfg above, with
#   swing_height     at_least, target RSP_SCR_CLEAR [0.06 m], scale 0.02: a foot that goes higher
#                    (stepping up a 56 mm riser) loses nothing, and the flat gait's 0.04 m still
#                    earns 37 % at the top of the swing, so there is a slope toward lifting more
#   flat_orientation -2.5 -> -1: the body has to tilt on steps and slopes (v2 did the same)
#   stand_pose       -2 (stage 3 of the flat task)
#   lateral_offset, lateral_speed, body_contact   v5's terms for the stair set, unchanged
# Terminations: time-out, tilt over 70 deg, and leaving the stair set sideways (v5). Not "body too
# low". Leaving the set ends the episode, which could pay a robot that is stuck at a riser; the
# curriculum then moves it down a level, where walking pays again. Watch Episode_Termination/off_course.

@configclass
class RspScratchFlatVEnvCfg(RspScratchV1EnvCfg):
    """The flat task with the front map in the observation: flat evaluation of a stair policy."""

    def __post_init__(self):
        super().__post_init__()
        _apply_front_scan(self)


@configclass
class RspScratchFlatVEnvCfg_PLAY(RspScratchFlatVEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
        if os.environ.get("RSP_EVAL_ROBUST") == "1":     # evaluate under the same disturbances (12/05)
            self.observations.policy.enable_corruption = True
            _robust_events(self)


def _robust_events(cfg):
    """Stronger disturbances from the environment (12/05, user: train with the robot's noise; board-plan.md 3):
      RSP_PUSH="v,lo,hi"        push: base velocity +-v m/s in x and y every lo..hi s (default events: 0.1, 10..15)
      RSP_GAINS="slo,shi,dlo,dhi" PD stiffness and damping scaled per reset (default 0.6..1.4, 0.5..2.0); a low
                                stiffness is a servo that sags under the body's weight
      RSP_MASS="lo,hi"          base mass added [kg] (default -0.3..0.3)
    The events are rebuilt from walk_v2.EventCfg, so this also works on a PLAY config that set them to None."""
    from .walk_v2 import EventCfg as _Ev
    ev = _Ev()
    if os.environ.get("RSP_PUSH"):
        v, lo, hi = (float(x) for x in os.environ["RSP_PUSH"].split(","))
        cfg.events.push_robot = ev.push_robot
        cfg.events.push_robot.interval_range_s = (lo, hi)
        cfg.events.push_robot.params = {"velocity_range": {"x": (-v, v), "y": (-v, v)}}
    if os.environ.get("RSP_GAINS"):
        slo, shi, dlo, dhi = (float(x) for x in os.environ["RSP_GAINS"].split(","))
        cfg.events.actuator_gains = ev.actuator_gains
        cfg.events.actuator_gains.params["stiffness_distribution_params"] = (slo, shi)
        cfg.events.actuator_gains.params["damping_distribution_params"] = (dlo, dhi)
    if os.environ.get("RSP_MASS"):
        lo, hi = (float(x) for x in os.environ["RSP_MASS"].split(","))
        cfg.events.add_base_mass = ev.add_base_mass
        cfg.events.add_base_mass.params["mass_distribution_params"] = (lo, hi)


@configclass
class RspScratchMixedV1EnvCfg(RspMixedV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _scratch_action(self)
        _commanded_joint_obs(self)
        _robust_events(self)
        old, r = self.rewards, RewardsCfg()
        r.swing_height.params.update(height=_f("RSP_SCR_CLEAR", 0.06), scale=0.02, at_least=True)
        r.swing_height.weight = _f("RSP_SCR_CLEAR_W", r.swing_height.weight)   # 12/13 r1h: lift higher
        w = _f("RSP_HIT_W", 0.0)                                                # 12/13 r1h: riser_hit
        if w != 0.0:
            r.riser_hit = RewTerm(func=riser_hit, weight=w, params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="end_.*|tibla_.*|femur_.*"),
                "push": _f("RSP_HIT_PUSH", 2.0)})
        w = _f("RSP_EDGE_W", 0.0)                                               # 12/14: foot_on_edge
        if w != 0.0:
            from rospider_rl.terrains import STEP_WIDTH, TERRAIN_SIZE
            r.foot_on_edge = RewTerm(func=foot_on_edge, weight=w, params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET), "band": _f("RSP_EDGE_BAND", 0.02),
                "edges": tuple(set_edge_x(tread=STEP_WIDTH, size=TERRAIN_SIZE))})
        w = _f("RSP_SLIDE_W", 0.0)                                              # 12/14: foot_slide
        if w != 0.0:
            r.foot_slide = RewTerm(func=foot_slide, weight=w, params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
        w = _f("RSP_HEADKEEP_W", 0.0)                                           # 12/16 r1l: heading_keep
        if w != 0.0:
            r.heading_keep = RewTerm(func=heading_keep, weight=w, params={
                "std": _f("RSP_HEADKEEP_STD", 0.1), "cap": _f("RSP_HEADKEEP_CAP", 4.0)})
        r.flat_orientation.weight = -1.0
        r.stand_pose.weight = _f("RSP_STAND_W", -2.0)
        r.lateral_offset, r.lateral_speed = old.lateral_offset, old.lateral_speed
        if getattr(old, "body_contact", None) is not None:
            r.body_contact = old.body_contact
        self.rewards = r
        self.terminations.base_too_low = None
        if os.environ.get("RSP_START_X"):
            # 12/13 r1h: start distance to the first riser. The set's start is 0.40 m before it and the
            # front feet are 0.19 m ahead of base_link, so the old +-0.25 put the front feet up to 4 cm
            # into the first step; -0.35,0.18 = base 0.22-0.75 m, front feet 0.03-0.56 m before it.
            self.events.reset_base.params["pose_range"] = {
                **self.events.reset_base.params["pose_range"], "x": _range("RSP_START_X", "-0.25,0.25")}


@configclass
class RspScratchMixedV1EnvCfg_PLAY(RspScratchMixedV1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
        if os.environ.get("RSP_EVAL_ROBUST") == "1":     # evaluate under the same disturbances (12/05)
            self.observations.policy.enable_corruption = True
            _robust_events(self)


# ---- ordinary stairs (docs/design/scratch-plan.md section 9, user 11/21) -------------------------
#
# Rsp-ScratchHouse-v1: Rsp-ScratchMixed-v1 with building stairs in place of the 56 mm stair set.
# The user's target is riser 150-180 mm and tread 260-300 mm; flat and rough ground stay in the
# same policy. The servo conditions are v2's (measured speed, delay, commanded joints): the
# script passes them (rl/scripts/scratch_house.sh), because walk_v3 reads some at import.
#
# Terrain (house_terrain): 4 m tiles, the robot starts in the middle and is commanded forward
# with a heading hold to +x ("free" columns of the mixed command).
#   up_26 / up_28 / up_30      a pit of stairs (Isaac Lab inverted pyramid): climb out, 5 steps
#   down_26 / down_28 / down_30  a pyramid: walk down, 5 steps
#   boxes, noise, slope_up, slope_down, flat   as in the mixed task
# The riser rises over the 10 rows from RSP_HOUSE_RISER[0] to [1] (default 0.02 to 0.18 m), so
# rows 9-10 are the target and the first rows are what the start policy can already walk.
# promote_fraction 0.47 (RSP_PROMOTE): 1.88 m from the start = past the last step (0.5 m of
# platform + 5 treads); the stair set's 0.72 would be outside the tile.
#
# Not known (11/21): whether this robot can climb 150-180 mm at all. The body stands 68 mm above
# the feet and the best stair policy so far passes 86 mm in 27 % of runs. The legs can put the
# feet 175 mm below base_link and 200 mm above it, so it is not ruled out by reach; torque and
# the body touching the step edge are the open questions. The curriculum level reached is the answer.
def house_terrain():
    import os

    import isaaclab.terrains as terrain_gen
    from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
    lo, hi = (float(v) for v in (os.environ.get("RSP_HOUSE_RISER") or "0.02,0.18").split(","))
    treads = [float(v) for v in (os.environ.get("RSP_HOUSE_TREAD") or "0.26,0.28,0.30").split(",")]
    p_up, p_down, p_rough, p_slope, p_flat = (
        float(v) for v in (os.environ.get("RSP_HOUSE_MIX") or "0.30,0.20,0.15,0.10,0.25").split(","))
    rough_h, slope = _f("RSP_ROUGH_H", 0.03), _f("RSP_SLOPE", 0.21)
    subs = {}
    for t in treads:
        n = f"{int(round(t * 100))}"
        kw = dict(step_height_range=(lo, hi), step_width=t, platform_width=1.0, border_width=0.25, holes=False)
        subs[f"up_{n}"] = terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=p_up / len(treads), **kw)
        subs[f"down_{n}"] = terrain_gen.MeshPyramidStairsTerrainCfg(proportion=p_down / len(treads), **kw)
    flights = _f("RSP_HOUSE_FLIGHT", 0.0)     # share of the stair columns that are varied straight flights
    if flights > 0:                           # (flight_terrain.py, scratch-plan.md 9.7); 1 = no pyramids
        from .flight_terrain import FlightStairsCfg
        for n in list(subs):
            subs[n].proportion *= 1.0 - flights
        subs["flight_up"] = FlightStairsCfg(proportion=p_up * flights, riser_range=(lo, hi), start="bottom")
        subs["flight_down"] = FlightStairsCfg(proportion=p_down * flights, riser_range=(lo, hi), start="top")
        subs = {n: c for n, c in subs.items() if c.proportion > 0}
    subs["boxes"] = terrain_gen.MeshRandomGridTerrainCfg(
        proportion=0.6 * p_rough, grid_width=0.15, grid_height_range=(0.005, rough_h), platform_width=0.6)
    subs["noise"] = terrain_gen.HfRandomUniformTerrainCfg(
        proportion=0.4 * p_rough, noise_range=(0.0, 0.02), noise_step=0.005, downsampled_scale=0.1, border_width=0.25)
    subs["slope_down"] = terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=0.5 * p_slope, slope_range=(0.0, slope), platform_width=0.6, border_width=0.25)
    subs["slope_up"] = terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=0.5 * p_slope, slope_range=(0.0, slope), platform_width=0.6, border_width=0.25, inverted=True)
    subs["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=p_flat)
    if flights > 0:                           # a flight with its far side needs 6 m, and the box terrain needs a square tile that is not a multiple of its 0.15 m grid
        return TerrainGeneratorCfg(
            size=(6.2, 6.2), border_width=20.0, num_rows=10, num_cols=20, horizontal_scale=0.05, vertical_scale=0.005,
            slope_threshold=0.75, use_cache=False, curriculum=True, sub_terrains=subs)
    return TerrainGeneratorCfg(
        size=(4.0, 4.0), border_width=20.0, num_rows=10, num_cols=20, horizontal_scale=0.05, vertical_scale=0.005,
        slope_threshold=0.75, use_cache=False, curriculum=True, sub_terrains=subs)


@configclass
class RspScratchHouseV1EnvCfg(RspScratchMixedV1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = house_terrain()
        self.curriculum.terrain_levels.params["promote_fraction"] = _f("RSP_PROMOTE", 0.47)
        # the body has to pitch about 30 deg on these stairs; the mixed task's -1 would pay for not climbing
        self.rewards.flat_orientation.weight = _f("RSP_FLAT_W", -0.25)
        # reward rounds of 11/22 (scratch-plan.md 9.4); every one is off unless its variable is set
        if _f("RSP_CLIMB_W", 0.0) > 0:
            self.rewards.climb = RewTerm(func=climb_gain, weight=_f("RSP_CLIMB_W", 0.0), params={
                "feet_cfg": SceneEntityCfg("robot", body_names=FEET)})
        if os.environ.get("RSP_OFFFEET_W"):      # legs touching the terrain: a tibia on a step edge is part of climbing
            self.rewards.off_feet_support.weight = _f("RSP_OFFFEET_W", -5.0)
        if os.environ.get("RSP_TILT_W"):
            self.rewards.over_tilt = RewTerm(func=over_tilt, weight=_f("RSP_TILT_W", 0.0), params={
                "limit": _f("RSP_TILT_LIMIT", 0.70)})
        if os.environ.get("RSP_FALL_W"):
            # Tipping over had no price of its own: 27 % of f6's training episodes ended by it, and the only
            # loss was the reward of the rest of the episode (11/22). The weight is multiplied by the step
            # (0.055 s): -200 is -11 at the fall, about what 4 s of walking earns.
            self.rewards.fall = RewTerm(func=mdp.is_terminated_term, weight=_f("RSP_FALL_W", 0.0),
                                        params={"term_keys": "base_tilted"})
        _apply_body_clearance(self)              # RSP_CLEAR_W / RSP_CLEAR_MIN (walk_v3.py)
        if os.environ.get("RSP_TORQUE_W"):       # -0.04 in RewardsCfg
            self.rewards.torque.weight = _f("RSP_TORQUE_W", -0.04)
        if os.environ.get("RSP_HOUSE_VX"):       # forward command on stairs, rough ground and slopes
            self.commands.base_velocity.ranges.lin_vel_x = _range("RSP_HOUSE_VX", "0.08,0.22")


@configclass
class RspScratchHouseV1EnvCfg_PLAY(RspScratchHouseV1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
