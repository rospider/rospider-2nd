"""Rsp-Flat-v2: flat-ground walking for rospider_walk, built on Isaac Lab's Spot flat task.

Why a new task (docs/experiments/2026-11-08-stairs-training.md 6.2-6.6): every v1 policy
stopped at the first riser. The v1 tasks inherited rospider-rl's reward pile (30+ terms)
and its incremental action, and the policy kept finding still postures that those terms
paid for (kneeling with feet held up, a still tripod). A scripted open-loop tripod gait
crosses the whole set at 10-25 mm, so the model can climb; the task design could not.

What is taken from Isaac Lab's Spot flat task (isaaclab_tasks/.../velocity/config/spot):
  action       absolute joint position = stance + scale * a (JointPositionAction), not
               incremental. The gait cannot stall in a fixed point of its own joint state.
  rewards      Spot's set, small and gait-shaped: linear / angular velocity tracking with an
               abs-exponential kernel (standing still with a forward command scores low),
               air time with a mode time (pays alternating steps, not still feet), a
               synchronised-pairs gait reward (here the two tripods), foot clearance only
               while the foot moves, and penalties on action change, air-time variance,
               base motion and orientation, foot slip, joint acceleration / position /
               torque / velocity.
  commands     standing envs 10 %, resampled every 10 s, omni-directional (scaled down).
What is not taken:
  base linear velocity in the actor (the real robot has only an IMU), body contact
  termination (the folded arm sits low at the front; base too low / tilted end it instead).
Scales are set for a 3.3 kg hexapod walking at 0.1-0.25 m/s instead of a 32 kg quadruped
at up to 3 m/s; each changed value says why below.
"""
from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
import torch
from isaaclab.envs import mdp
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp import rewards as spot
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from . import mdp_v1
from .walk_asset import BASE_ABOVE_FEET, ROSPIDER_WALK_CFG

FEET = "end_.*"
BASE = "base_link"
TRIPOD_A = ("end_LF", "end_RM", "end_LR")
TRIPOD_B = ("end_RF", "end_LM", "end_RR")


def _f(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


# ---- hexapod versions of Spot terms ------------------------------------------------------------

def air_time(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, mode_time: float,
             velocity_threshold: float, command_name: str = "base_velocity") -> torch.Tensor:
    """Spot's air_time_reward for any number of feet (Spot's expands to 4)."""
    s = env.scene.sensors[sensor_cfg.name]
    a = env.scene[asset_cfg.name]
    air = s.data.current_air_time[:, sensor_cfg.body_ids]
    con = s.data.current_contact_time[:, sensor_cfg.body_ids]
    t_max = torch.max(air, con)
    t_min = torch.clip(t_max, max=mode_time)
    stance = torch.clip(con - air, -mode_time, mode_time)
    cmd = torch.norm(env.command_manager.get_command(command_name), dim=1).unsqueeze(1)
    vel = torch.linalg.norm(a.data.root_lin_vel_b[:, :2], dim=1).unsqueeze(1)
    moving = (cmd > 0.0) | (vel > velocity_threshold)
    r = torch.where(moving, torch.where(t_max < mode_time, t_min, torch.zeros_like(t_min)), stance)
    return r.sum(dim=1)


class TripodGaitReward(ManagerTermBase):
    """Spot's GaitReward for an alternating tripod: feet within a tripod in sync, the
    left/right pairs (which sit in opposite tripods) out of sync. Product of exp terms."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.s = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.a = env.scene[cfg.params["asset_cfg"].name]
        idx = lambda names: [self.s.find_bodies(n)[0][0] for n in names]  # noqa: E731
        self.A, self.B = idx(TRIPOD_A), idx(TRIPOD_B)
        # left/right pairs: LF-RF, LM-RM, LR-RR
        lr = {n[-2:]: i for n, i in zip(TRIPOD_A + TRIPOD_B, self.A + self.B)}
        self.pairs = [(lr["LF"], lr["RF"]), (lr["LM"], lr["RM"]), (lr["LR"], lr["RR"])]

    def _sync(self, f0, f1, std, max_err):
        air, con = self.s.data.current_air_time, self.s.data.current_contact_time
        e = torch.clip((air[:, f0] - air[:, f1]) ** 2, max=max_err ** 2) + torch.clip((con[:, f0] - con[:, f1]) ** 2, max=max_err ** 2)
        return torch.exp(-e / std)

    def _async(self, f0, f1, std, max_err):
        air, con = self.s.data.current_air_time, self.s.data.current_contact_time
        e = torch.clip((air[:, f0] - con[:, f1]) ** 2, max=max_err ** 2) + torch.clip((con[:, f0] - air[:, f1]) ** 2, max=max_err ** 2)
        return torch.exp(-e / std)

    def __call__(self, env, std: float, max_err: float, velocity_threshold: float,
                 asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        r = torch.ones(env.num_envs, device=env.device)
        for g in (self.A, self.B):
            r = r * self._sync(g[0], g[1], std, max_err) * self._sync(g[1], g[2], std, max_err)
        for f0, f1 in self.pairs:
            r = r * self._async(f0, f1, std, max_err)
        cmd = torch.norm(env.command_manager.get_command("base_velocity"), dim=1)
        vel = torch.linalg.norm(self.a.data.root_lin_vel_b[:, :2], dim=1)
        return torch.where((cmd > 0.0) | (vel > velocity_threshold), r, torch.zeros_like(r))


class foot_clearance_rel(ManagerTermBase):
    """Spot's foot_clearance_reward with the height measured from where the foot last
    touched down instead of from world z = 0, so it means the same on a step:
    exp(-sum((lift - target)^2 * tanh(k |v_xy|)) / std)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._ref = torch.zeros(env.num_envs, len(cfg.params["asset_cfg"].body_ids or range(6)), device=env.device)

    def reset(self, env_ids=None):
        a = self._env.scene["robot"]
        ids = slice(None) if env_ids is None else env_ids
        feet = self.cfg.params["asset_cfg"].body_ids
        self._ref[ids] = a.data.body_pos_w[ids][:, feet, 2]

    def __call__(self, env, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, target_height: float,
                 std: float, tanh_mult: float, threshold: float = 1.0) -> torch.Tensor:
        a = env.scene[asset_cfg.name]
        z = a.data.body_pos_w[:, asset_cfg.body_ids, 2]
        c = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > threshold
        self._ref = torch.where(c, z, self._ref)
        err = torch.square((z - self._ref) - target_height)
        v = torch.tanh(tanh_mult * torch.norm(a.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
        return torch.exp(-torch.sum(err * v, dim=1) / std)


# ---- configuration -----------------------------------------------------------------------------

@configclass
class ActionsCfg:
    # stance + 0.5 a. The scripted gait that crosses the set uses coxa +-0.3 and femur +0.6 rad
    # (gait_probe.py); Spot uses 0.2 on joints with larger travel per radian.
    joint_pos = JointPositionActionCfg(asset_name="robot", joint_names=[".*_joint"],
                                       scale=_f("RSP_ACT_SCALE", 0.5), use_default_offset=True)


@configclass
class CommandsCfg:
    # Spot: vx -2..3, vy -1.5..1.5, wz -2..2 m/s, 10 % standing. Here about 1/12 of that:
    # Gazebo and the scripted gait walk at 0.15-0.25 m/s.
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot", resampling_time_range=(10.0, 10.0), rel_standing_envs=0.1,
        rel_heading_envs=0.0, heading_command=False, debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.15, 0.25), lin_vel_y=(-0.12, 0.12),
                                                    ang_vel_z=(-0.6, 0.6)))


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Spot's policy terms without base linear velocity; noise as read on the real bus servos
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.02, n_max=0.02))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-2.0, n_max=2.0))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5        # stands in for the missing linear velocity
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")},
                              clip=(-1.0, 1.0))
        feet_contact = ObsTerm(func=mdp_v1.foot_contact_obs,
                               params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    physics_material = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"), "static_friction_range": (0.4, 1.0),
        "dynamic_friction_range": (0.4, 0.8), "restitution_range": (0.0, 0.0), "num_buckets": 64})
    # Spot +-2.5 kg on 32 kg; here +-0.3 kg on 3.3 kg (battery, cables)
    add_base_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=BASE), "mass_distribution_params": (-0.3, 0.3),
        "operation": "add"})
    actuator_gains = EventTerm(func=mdp.randomize_actuator_gains, mode="reset", params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_joint"]), "stiffness_distribution_params": (0.6, 1.4),
        "damping_distribution_params": (0.5, 2.0), "operation": "scale", "distribution": "uniform"})
    reset_base = EventTerm(func=mdp.reset_root_state_uniform, mode="reset", params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
        "velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05),
                           "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3), "yaw": (-0.5, 0.5)}})
    reset_robot_joints = EventTerm(func=mdp.reset_joints_by_offset, mode="reset", params={
        "position_range": (-0.1, 0.1), "velocity_range": (-0.5, 0.5)})
    push_robot = EventTerm(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(10.0, 15.0),
                           params={"velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}})


@configclass
class RewardsCfg:
    # -- task (Spot weights; std scaled to the speed range)
    base_linear_velocity = RewTerm(func=spot.base_linear_velocity_reward, weight=5.0, params={
        "std": 0.1, "ramp_rate": 0.5, "ramp_at_vel": 1.0, "asset_cfg": SceneEntityCfg("robot")})
    base_angular_velocity = RewTerm(func=spot.base_angular_velocity_reward, weight=5.0, params={
        "std": 0.5, "asset_cfg": SceneEntityCfg("robot")})
    # Spot mode_time 0.3 s at 50 Hz; same here (scripted gait half period 0.5 s)
    air_time = RewTerm(func=air_time, weight=5.0, params={
        "mode_time": 0.3, "velocity_threshold": 0.05, "asset_cfg": SceneEntityCfg("robot"),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    gait = RewTerm(func=TripodGaitReward, weight=10.0, params={
        "std": 0.1, "max_err": 0.2, "velocity_threshold": 0.05,
        "asset_cfg": SceneEntityCfg("robot"), "sensor_cfg": SceneEntityCfg("contact_forces")})
    # Spot target 0.1 m, std 0.05; here 0.05 m lift (feet 70 mm below the hips) and std 0.01
    foot_clearance = RewTerm(func=foot_clearance_rel, weight=0.5, params={
        "target_height": _f("RSP_CLEAR_H", 0.05), "std": 0.01, "tanh_mult": 10.0,
        "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    # -- penalties (Spot)
    action_smoothness = RewTerm(func=spot.action_smoothness_penalty, weight=-1.0)
    air_time_variance = RewTerm(func=spot.air_time_variance_penalty, weight=-1.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    base_motion = RewTerm(func=spot.base_motion_penalty, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot")})
    base_orientation = RewTerm(func=spot.base_orientation_penalty, weight=-3.0,
                               params={"asset_cfg": SceneEntityCfg("robot")})
    foot_slip = RewTerm(func=spot.foot_slip_penalty, weight=-0.5, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "threshold": 1.0})
    joint_acc = RewTerm(func=spot.joint_acceleration_penalty, weight=-1.0e-4,
                        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_joint")})
    joint_pos = RewTerm(func=spot.joint_position_penalty, weight=-0.7, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*_joint"), "stand_still_scale": 5.0,
        "velocity_threshold": 0.05})
    joint_torques = RewTerm(func=spot.joint_torques_penalty, weight=-5.0e-4,
                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_joint")})
    joint_vel = RewTerm(func=spot.joint_velocity_penalty, weight=-1.0e-2,
                        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_joint")})
    # -- added: Spot terminates on leg contact; here weight on coxa/femur/tibia is penalised
    off_feet_support = RewTerm(func=mdp_v1.off_feet_support, weight=-5.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names="coxa_.*|femur_.*|tibla_.*")})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_too_low = DoneTerm(func=mdp_v1.base_below_feet, params={
        "minimum_height": 0.5 * BASE_ABOVE_FEET, "asset_cfg": SceneEntityCfg("robot", body_names=BASE),
        "feet_cfg": SceneEntityCfg("robot", body_names=FEET)})
    base_tilted = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)})


@configclass
class CurriculumCfg:
    pass


@configclass
class RspFlatV2EnvCfg(LocomotionVelocityRoughEnvCfg):
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # 50 Hz policy, 200 Hz physics. RSP_DECIMATION=11 gives 18.2 Hz, the real bus loop (18 servos
        # read and written at about 18 Hz, user 11/10); every term in seconds follows step_dt.
        self.decimation = int(_f("RSP_DECIMATION", 4))
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        self.scene.num_envs = 2048
        self.scene.env_spacing = 1.5
        self.scene.robot = ROSPIDER_WALK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link", offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.8, 0.6]),
            debug_vis=False, mesh_prim_paths=["/World/ground"])
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt


@configclass
class RspFlatV2EnvCfg_PLAY(RspFlatV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.32, 0.35, 0.40))
