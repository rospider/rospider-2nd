"""Rsp-Scratch-v1: walking learned from scratch, with no joint-space gait prior (flat ground first).

Why (user request 2026-11-16; docs/design/scratch-plan.md; sources in
research_notes/scratch-rl/sources.md): every policy since v3 is a residual on a hand-made tripod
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
from .walk_v3 import TRIPOD_PHASE, ResidualTripodActionCfg, _apply_front_scan, _f, gait_phase_obs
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
        rel = term.processed_actions - a.data.default_joint_pos[:, term._joint_ids]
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


@configclass
class RspScratchMixedV1EnvCfg(RspMixedV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _scratch_action(self)
        _commanded_joint_obs(self)
        old, r = self.rewards, RewardsCfg()
        r.swing_height.params.update(height=_f("RSP_SCR_CLEAR", 0.06), scale=0.02, at_least=True)
        r.flat_orientation.weight = -1.0
        r.stand_pose.weight = _f("RSP_STAND_W", -2.0)
        r.lateral_offset, r.lateral_speed = old.lateral_offset, old.lateral_speed
        if getattr(old, "body_contact", None) is not None:
            r.body_contact = old.body_contact
        self.rewards = r
        self.terminations.base_too_low = None


@configclass
class RspScratchMixedV1EnvCfg_PLAY(RspScratchMixedV1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
