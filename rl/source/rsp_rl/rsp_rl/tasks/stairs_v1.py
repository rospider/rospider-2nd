"""Rsp-Flat-v1 and Rsp-Stairs-v1: stair-set training on the new model (rospider_walk).

Design: docs/design/stairs-training.md. Built on rospider-rl's RospiderStairsEnvCfg
(terrain, hexapod rewards, incremental action), with:

  robot        rospider_walk.usd, official 70 mm stance, force drives, kp 100 kd 2
               armature 0.01 (walk_asset.py)
  heights      rescaled to the new stance (base 68 mm above the feet instead of 127 mm)
  actor obs    ang vel, gravity, command, joint pos/vel, last action, 5-step history,
               noise as read on the real bus servos
  critic obs   the same without noise or history, plus base linear velocity, height scan
               0.8 x 0.6 m, signed lateral offset, heading error, foot contacts
  base contact a penalty, not a termination (the folded arm sits low at the front)
  randomised   actuator kp x0.6-1.4, kd x0.5-2 (real servos not measured)
  staying on the set (mdp_v1.py): centre-line pursuit command, lateral offset and
               sideways speed penalties, termination 0.25 m off the line
  climbing     climb_feet: new highest mean height of the feet in contact (not the base,
               which the low stance can raise 0.17 m by straightening the legs);
               base_too_high penalises the base more than 40 mm above its stance height
  terrain      stair set 70 %, the same set 2 m wide 15 %, flat 15 %

Rsp-Flat-v1 is stage 1: flat ground, heading target over +-pi, no lateral terms. Same
observation and action spaces, so stage 2 continues from its checkpoint.

Settings (environment variables): RSP_PURSUIT [0.7] share of envs steered to the line,
RSP_LATERAL_W [-20], RSP_LATSPEED_W [-2], RSP_OFFCOURSE [0.25], RSP_TERM_W [-200],
RSP_SET_MIX ["0.7,0.15,0.15"] set / wide / flat, RSP_EPISODE_S [40], RSP_PROMOTE [0.72]
share of the 4 m tile to travel for promotion, RSP_PROGRESS_W [12].
"""
import math
import os

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from rospider_rl import mdp_hex
from rospider_rl.rospider_env_cfg import RospiderStairsEnvCfg
from rospider_rl.terrains import STEP_WIDTH, TERRAIN_SIZE, RospiderSetStairsCfg

from . import mdp_v1
from .walk_asset import BASE_ABOVE_FEET, ROSPIDER_WALK_CFG

FEET = "end_.*"
BASE = "base_link"
CMD = {"command_name": "base_velocity"}


def _f(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


def set_terrain(mix: str | None = None) -> TerrainGeneratorCfg:
    p_set, p_wide, p_flat = (float(v) for v in (mix or os.environ.get("RSP_SET_MIX") or "0.7,0.15,0.15").split(","))
    # RSP_RISER "lo,hi" or one value [m]. 11/09: the real set is being rebuilt with 56 mm risers
    # (rospider-rl 0c2757f), and training is fixed there.
    rr = [float(v) for v in (os.environ.get("RSP_RISER") or "0.010,0.050").split(",")]
    riser_range = (rr[0], rr[-1])
    subs = {"set": RospiderSetStairsCfg(proportion=p_set, riser_range=riser_range, tread=STEP_WIDTH,
                                        width=0.60, landing=0.60, layers=4)}
    if p_wide > 0:
        subs["wide"] = RospiderSetStairsCfg(proportion=p_wide, riser_range=riser_range, tread=STEP_WIDTH,
                                            width=2.0, landing=0.60, layers=4)
    if p_flat > 0:
        subs["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=p_flat)
    return TerrainGeneratorCfg(
        size=(TERRAIN_SIZE, TERRAIN_SIZE), border_width=20.0, num_rows=10, num_cols=20,
        horizontal_scale=0.05, vertical_scale=0.005, slope_threshold=0.75,
        use_cache=False, curriculum=True, sub_terrains=subs)


@configclass
class CriticCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params=CMD)
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
    actions = ObsTerm(func=mdp.last_action)
    height_scan = ObsTerm(func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")},
                          clip=(-1.0, 1.0))
    lateral = ObsTerm(func=mdp_v1.lateral_offset_obs, params=CMD)
    heading_err = ObsTerm(func=mdp_v1.heading_error_obs, params=CMD)
    feet_contact = ObsTerm(func=mdp_v1.foot_contact_obs,
                           params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class RspStairsV1EnvCfg(RospiderStairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # robot and terrain
        self.scene.robot = ROSPIDER_WALK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_generator = set_terrain()
        self.scene.terrain.max_init_terrain_level = 2
        # The set needs 2.9 m forward (0.4 m approach + 2.4 m set + margin). 11/09 rounds s1-s4
        # with rospider-rl's 25 s episode and promotion at 1.4 m (top landing) never needed the
        # descent: the policy averaged 0.03 m/s on the set and terrain level stayed near 1.
        # 40 s at the 0.10 m/s command floor is 4 m; promotion now needs the whole set.
        self.episode_length_s = _f("RSP_EPISODE_S", 40.0)
        self.curriculum.terrain_levels.params["promote_fraction"] = _f("RSP_PROMOTE", 0.72)   # 2.9 m of 4 m
        self.curriculum.terrain_levels.params["demote_fraction"] = 0.12                      # < 0.48 m
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link", offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.8, 0.6]),
            debug_vis=False, mesh_prim_paths=["/World/ground"])
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # actor observations: noise as on the real bus servos (donghee)
        p = self.observations.policy
        p.base_ang_vel.noise = Unoise(n_min=-0.2, n_max=0.2)
        p.projected_gravity.noise = Unoise(n_min=-0.05, n_max=0.05)
        p.joint_pos.noise = Unoise(n_min=-0.02, n_max=0.02)
        p.joint_vel.noise = Unoise(n_min=-2.0, n_max=2.0)
        self.observations.critic = CriticCfg()
        # gait clock (mdp_v1): sin/cos phase in both groups, and a tripod contact schedule
        period = _f("RSP_GAIT_PERIOD", 0.6)
        if _f("RSP_GAIT_CLOCK", 0.0) > 0:
            p.gait_clock = ObsTerm(func=mdp_v1.gait_clock_obs, params={"period": period})
            self.observations.critic.gait_clock = ObsTerm(func=mdp_v1.gait_clock_obs, params={"period": period})

        # command along the set, with centre-line pursuit in part of the envs
        self.commands.base_velocity = mdp_v1.CenterlineVelocityCommandCfg(
            asset_name="robot", resampling_time_range=(self.episode_length_s, self.episode_length_s),
            rel_standing_envs=0.0, rel_heading_envs=1.0, heading_command=True,
            heading_control_stiffness=1.0, debug_vis=False,
            pursuit_fraction=_f("RSP_PURSUIT", 0.7), lookahead=0.5, max_correction=0.35,
            ranges=mdp_v1.CenterlineVelocityCommandCfg.Ranges(
                lin_vel_x=(0.10, 0.22), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0)))
        self.events.reset_base.params["pose_range"] = {"x": (-0.25, 0.25), "y": (-0.06, 0.06), "yaw": (-0.3, 0.3)}
        self.events.reset_robot_joints.params["position_range"] = (-0.05, 0.05)
        self.events.actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_joint"]),
                    "stiffness_distribution_params": (0.6, 1.4), "damping_distribution_params": (0.5, 2.0),
                    "operation": "scale", "distribution": "uniform"})

        # rewards kept from rospider-rl's 11/07 set training (set_weights.env), heights rescaled
        r = self.rewards
        r.base_clearance.weight = -20.0
        r.base_clearance.params["target_height"] = 0.80 * BASE_ABOVE_FEET   # 54 mm
        r.base_tilt.weight, r.base_tilt.params["limit"] = -20.0, 0.45
        # climbing is measured at the feet (base height can be raised by posture, see mdp_v1)
        r.climb_progress.weight = 0.0
        r.climb_feet = RewTerm(func=mdp_v1.climb_feet, weight=250.0, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET), "min_feet": 3})
        r.base_too_high = RewTerm(func=mdp_v1.base_too_high, weight=-20.0, params={
            "max_height": BASE_ABOVE_FEET + 0.04,
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE),
            "feet_cfg": SceneEntityCfg("robot", body_names=FEET)})
        # lifting pays only while the foot moves, and support on shins is penalised (11/09: the
        # policy knelt on the front shins at the first riser and held four feet up, mdp_v1)
        r.foot_clearance = RewTerm(func=mdp_v1.foot_clearance_moving, weight=1.5, params={
            **CMD, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET), "target_height": 0.07, "v_ref": 0.15})
        r.off_feet_support = RewTerm(func=mdp_v1.off_feet_support, weight=_f("RSP_OFFFEET_W", -5.0), params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="coxa_.*|femur_.*|tibla_.*")})
        r.action_mag.weight = -0.0025
        r.ang_vel_xy_l2.weight = -0.05
        r.base_scrape.weight = -2.0
        r.base_scrape.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=BASE)
        r.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names="coxa_.*|femur_.*")
        # added
        r.stumble = RewTerm(func=mdp_v1.stumble, weight=-0.5,
                            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="end_.*|tibla_.*")})
        # 4 -> 12 (11/09): at 4, walking at 0.15 m/s earned 0.6/s, while velocity
        # tracking (std 0.15) still paid 0.6/s standing still, so creeping cost little.
        r.progress_line = RewTerm(func=mdp_v1.progress_along_line, weight=_f("RSP_PROGRESS_W", 12.0), params=CMD)
        r.heading_align = RewTerm(func=mdp_v1.heading_alignment, weight=0.5, params={**CMD, "std": 0.25})
        r.lateral_offset = RewTerm(func=mdp_v1.lateral_offset, weight=_f("RSP_LATERAL_W", -20.0),
                                   params={**CMD, "deadband": 0.03})
        r.lateral_speed = RewTerm(func=mdp_v1.lateral_speed, weight=_f("RSP_LATSPEED_W", -2.0), params=CMD)
        if _f("RSP_GAIT_CLOCK", 0.0) > 0:
            # contact_number (3 feet down) and tripod_antiphase (one tripod down, one up) are both
            # at their maximum when the robot stands still on one tripod; every v1 policy froze
            # that way at the first riser. The clock schedule replaces them.
            r.contact_number.weight = 0.0
            r.tripod_antiphase.weight = 0.0
            r.gait_schedule = RewTerm(func=mdp_v1.gait_schedule, weight=_f("RSP_GAIT_W", 2.0), params={
                **CMD, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "period": period})
        r.termination = RewTerm(func=mdp.is_terminated, weight=_f("RSP_TERM_W", -200.0))

        # terminations
        t = self.terminations
        t.base_contact = None
        t.base_too_low.params["minimum_height"] = 0.5 * BASE_ABOVE_FEET   # 34 mm
        t.base_tilted.params["limit"] = math.radians(70.0)
        limit = _f("RSP_OFFCOURSE", 0.25)
        t.off_course = DoneTerm(func=mdp_v1.off_course, params={**CMD, "limit": limit}) if limit > 0 else None


@configclass
class RspFlatV1EnvCfg(RspStairsV1EnvCfg):
    """Stage 1: flat ground, any heading."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
        c = self.commands.base_velocity
        c.ranges.heading = (-math.pi, math.pi)
        c.pursuit_fraction = 0.0
        self.events.reset_base.params["pose_range"] = {"x": (-0.25, 0.25), "y": (-0.25, 0.25), "yaw": (-math.pi, math.pi)}
        r = self.rewards
        r.climb_feet.weight = 0.0
        r.lateral_offset.weight = 0.0
        r.lateral_speed.weight = -1.0
        r.flat_orientation_l2.weight = -0.5
        r.lin_vel_z_l2.weight = -0.5
        self.terminations.off_course = None


@configclass
class RspStairsV1EnvCfg_PLAY(RspStairsV1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.32, 0.35, 0.40), roughness=0.85, metallic=0.0)
