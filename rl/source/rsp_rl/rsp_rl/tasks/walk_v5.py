"""Rsp-Mixed-v5: v4 with the sideways prior, a command mix by kind, and rewards that count.

Why (docs/design/v5-plan.md steps B and C, approved 2026-11-16). Measured on v4 (11/15):
  backward  the prior alone walks at 112 % of the command, the policy at 55 %: the residual
            cuts it. The linear velocity reward hardly tells the two apart (2.9 against 3.1 /s).
  sideways  the prior had no vy term; the policy reached 63-75 %.
  learning  the action noise std had fallen to 0.03 and the adaptive schedule sat at its
            floor (1e-5) for the whole run, so 300 flat-only iterations moved nothing.
  torque    Spot's joint_torques_penalty is the norm of the torque at -5e-4: -0.002 /s.

Same observations (730) and actions (18) as v4, so v4 checkpoints continue. What changes, each
with its switch (the value in brackets is the v5 default; the v4 value turns it off):

  RSP_PRIOR_VY [1.0; 0]      sideways part of the tripod prior (walk_v3, leg_kin). Prior alone:
                             0.075 m/s for a 0.08 command, other directions unchanged.
  RSP_FLAT_MODES [0.25,0.20,0.20,0.15,0.10,0.10; empty]
                             flat columns draw the kind of command: forward, backward,
                             sideways, turn, mixed, stand (walk_v4.MixedVelocityCommand).
  RSP_LINVEL_STD [0.05; 0.1] std of the linear velocity reward exp(-|error| / std). At 0.1 a
                             robot standing under a 0.10 m/s command earns 37 %, at 0.05 14 %.
  RSP_TORQUE_W [-0.04; 0]    sum of squared joint torque, times RSP_TORQUE_STAND [5] while no
                             motion is commanded (the servos heat up standing: 54 C in 3 min).
                             About -0.3 /s walking on flat ground, 2-3 % of the reward.

  RSP_AVGVEL_W [4.0; 0]      reward on the body velocity averaged over about a gait cycle (time
                             constant RSP_AVGVEL_TAU [0.5 s]): exp(-|command - average| / RSP_AVGVEL_STD
                             [0.03]). Added after the first pilot (11/16): the per-step reward above
                             pays for a steady velocity, not for the right mean. Walking backward at
                             55 % and at 112 % of the command earned the same 2.9 /s, because the body
                             speed swings within every step of the gait.

  RSP_AVGYAW_W [2.0; 0]       
                             the same for the yaw rate: exp(-|command - average| / RSP_AVGYAW_STD [0.1 rad/s]).
                             Added after the main runs (11/16): turning on the spot reached 77-87 % of
                             0.4 rad/s in all three seeds.
  RSP_ROLL_W [0; tried -5, -10]      
                             |sideways part of the gravity direction in the body frame| (the sine of
                             the roll angle), on flat columns only. The averaged velocity reward made
                             the residual larger and the roll RMS at forward 0.22 m/s went from 2.5
                             to 4.2-4.7 deg in all three seeds; the prior alone holds 0.14 deg. Stairs
                             and slopes are left out: the body has to tilt there.
  RSP_FLATRES_W [0; trying -0.3, -1.0]
                             sum of squared action on flat columns whose front map is on (not a
                             blackout episode). The roll penalty treats the symptom; the cause is a
                             residual of 0.26-0.31 rad per joint on flat ground, where the prior alone
                             walks at 94-112 % of the command. Blackout episodes are left out on
                             purpose: a map of zeros can be the stair set walked blind, and the roll
                             penalty, which did not make that difference, took the blind 56 mm set
                             from 0.60 to 0.43. A seen flat map is not all zeros (mount bias, noise).

Exploration is restored outside the task: rl/scripts/set_noise.py on the start checkpoint.
"""
from __future__ import annotations

import os

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .walk_v3 import _f, _lat_coef
from .walk_v4 import RspMixedV4EnvCfg


def joint_torque_sq(env, asset_cfg: SceneEntityCfg, stand_scale: float, move_threshold: float = 0.03,
                    command_name: str = "base_velocity") -> torch.Tensor:
    """Sum of squared joint torque [(N.m)^2], scaled up while no motion is commanded."""
    tau = env.scene[asset_cfg.name].data.applied_torque[:, asset_cfg.joint_ids]
    cmd = env.command_manager.get_command(command_name)
    standing = (cmd[:, :2].norm(dim=1) <= move_threshold) & (cmd[:, 2].abs() <= move_threshold)
    return tau.square().sum(dim=1) * torch.where(standing, stand_scale, 1.0)


class avg_velocity_tracking(ManagerTermBase):
    """exp(-|commanded xy velocity - body xy velocity low-passed with time constant tau| / std)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.avg = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        self.avg[env_ids if env_ids is not None else slice(None)] = 0.0

    def __call__(self, env, std: float, tau: float, command_name: str = "base_velocity",
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        v = env.scene[asset_cfg.name].data.root_lin_vel_b[:, :2]
        self.avg += (v - self.avg) * min(1.0, env.step_dt / tau)
        err = (env.command_manager.get_command(command_name)[:, :2] - self.avg).norm(dim=1)
        return torch.exp(-err / std)


class avg_yaw_tracking(ManagerTermBase):
    """exp(-|commanded yaw rate - body yaw rate low-passed with time constant tau| / std)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.avg = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.avg[env_ids if env_ids is not None else slice(None)] = 0.0

    def __call__(self, env, std: float, tau: float, command_name: str = "base_velocity",
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        w = env.scene[asset_cfg.name].data.root_ang_vel_b[:, 2]
        self.avg += (w - self.avg) * min(1.0, env.step_dt / tau)
        return torch.exp(-(env.command_manager.get_command(command_name)[:, 2] - self.avg).abs() / std)


def flat_roll(env, command_name: str = "base_velocity",
              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """|sin(roll)| on flat columns, 0 elsewhere (everywhere if the command has no terrain kinds)."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b[:, 1].abs()
    flat = getattr(env.command_manager.get_term(command_name), "is_flat_env", None)
    return g if flat is None else g * flat


def flat_residual(env, command_name: str = "base_velocity", action_name: str = "joint_pos") -> torch.Tensor:
    """Sum of squared action on flat columns with the front map on, 0 elsewhere."""
    a2 = env.action_manager.action.square().sum(dim=1)
    flat = getattr(env.command_manager.get_term(command_name), "is_flat_env", None)
    black = getattr(env.action_manager.get_term(action_name), "scan_black", None)
    if flat is not None:
        a2 = a2 * flat
    return a2 if black is None else a2 * ~black


@configclass
class RspMixedV5EnvCfg(RspMixedV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        gain = _f("RSP_PRIOR_VY", 1.0)
        if gain > 0:
            self.actions.joint_pos.lat_gain = gain
            self.actions.joint_pos.lat_coef = _lat_coef()
        modes = os.environ.get("RSP_FLAT_MODES", "0.25,0.20,0.20,0.15,0.10,0.10")
        if modes:
            self.commands.base_velocity.flat_modes = tuple(float(v) for v in modes.split(","))
            self.commands.base_velocity.flat_resample_s = (5.0, 10.0)
        self.commands.base_velocity.set_back = _f("RSP_SET_BACK", 0.0)   # walk_v4.MixedVelocityCommand._set_plan
        self.commands.base_velocity.set_turn = _f("RSP_SET_TURN", 0.0)
        if os.environ.get("RSP_SET_TURN_S"):   # 12/14 r1j: in-place turn length on the set [s] "lo,hi" (default 2-4)
            self.commands.base_velocity.set_turn_s = tuple(float(v) for v in os.environ["RSP_SET_TURN_S"].split(","))
        self.rewards.base_linear_velocity.params["std"] = _f("RSP_LINVEL_STD", 0.05)
        w = _f("RSP_AVGVEL_W", 4.0)
        if w != 0.0:
            self.rewards.avg_velocity = RewTerm(func=avg_velocity_tracking, weight=w, params={
                "std": _f("RSP_AVGVEL_STD", 0.03), "tau": _f("RSP_AVGVEL_TAU", 0.5)})
        w = _f("RSP_AVGYAW_W", 2.0)
        if w != 0.0:
            self.rewards.avg_yaw = RewTerm(func=avg_yaw_tracking, weight=w, params={
                "std": _f("RSP_AVGYAW_STD", 0.1), "tau": _f("RSP_AVGVEL_TAU", 0.5)})
        w = _f("RSP_ROLL_W", 0.0)
        if w != 0.0:
            self.rewards.flat_roll = RewTerm(func=flat_roll, weight=w)
        w = _f("RSP_FLATRES_W", 0.0)
        if w != 0.0:
            self.rewards.flat_residual = RewTerm(func=flat_residual, weight=w)
        w = _f("RSP_TORQUE_W", -0.04)
        if w != 0.0:
            self.rewards.joint_torque_sq = RewTerm(func=joint_torque_sq, weight=w, params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_joint"),
                "stand_scale": _f("RSP_TORQUE_STAND", 5.0)})


@configclass
class RspMixedV5EnvCfg_PLAY(RspMixedV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
