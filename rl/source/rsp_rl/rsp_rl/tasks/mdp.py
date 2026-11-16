"""Reward and termination terms for direction-following on the stair set.

The stair set runs along the heading target (world +x) and is only 0.60 m wide for a
0.37 m support polygon, so leaving the centre line by more than about 0.11 m puts feet
over the edge. These terms make "go along the set" explicit instead of leaving it to the
velocity-tracking reward, which is in the body frame and does not see where the set is.
"""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

ROBOT = SceneEntityCfg("robot")


def _heading(env, command_name: str) -> torch.Tensor:
    return env.command_manager.get_term(command_name).heading_target


def _lateral(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sideways distance from the line through the env origin along the heading target [m]."""
    asset = env.scene[asset_cfg.name]
    h = _heading(env, command_name)
    p = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return (torch.cos(h) * p[:, 1] - torch.sin(h) * p[:, 0]).abs()


def progress_along_heading(env, command_name: str = "base_velocity",
                           asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """World-frame speed along the heading target, capped at the forward command [m/s].
    Summed over an episode (the reward manager multiplies by dt) it is the distance made
    along the set, so descending to the far end pays as much as climbing."""
    asset = env.scene[asset_cfg.name]
    h = _heading(env, command_name)
    v = asset.data.root_lin_vel_w[:, 0] * torch.cos(h) + asset.data.root_lin_vel_w[:, 1] * torch.sin(h)
    vmax = env.command_manager.get_command(command_name)[:, 0].clamp(min=0.0)
    return torch.minimum(v, vmax)


def heading_alignment(env, std: float = 0.25, command_name: str = "base_velocity",
                      asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """exp(-(heading error / std)^2). The policy can see the error through the yaw-rate
    command, which the heading controller sets to k x error."""
    asset = env.scene[asset_cfg.name]
    err = wrap_to_pi(_heading(env, command_name) - asset.data.heading_w)
    return torch.exp(-(err / std) ** 2)


def lateral_offset(env, deadband: float = 0.05, command_name: str = "base_velocity",
                   asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Sideways distance from the centre line beyond the deadband [m] (use a negative weight)."""
    return (_lateral(env, command_name, asset_cfg) - deadband).clamp(min=0.0)


def off_course(env, limit: float = 0.35, command_name: str = "base_velocity",
               asset_cfg: SceneEntityCfg = ROBOT) -> torch.Tensor:
    """Termination: base more than `limit` from the centre line (set half width 0.30 m)."""
    return _lateral(env, command_name, asset_cfg) > limit
