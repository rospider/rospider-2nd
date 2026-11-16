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
        self.rewards.base_linear_velocity.params["std"] = _f("RSP_LINVEL_STD", 0.05)
        w = _f("RSP_AVGVEL_W", 4.0)
        if w != 0.0:
            self.rewards.avg_velocity = RewTerm(func=avg_velocity_tracking, weight=w, params={
                "std": _f("RSP_AVGVEL_STD", 0.03), "tau": _f("RSP_AVGVEL_TAU", 0.5)})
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
