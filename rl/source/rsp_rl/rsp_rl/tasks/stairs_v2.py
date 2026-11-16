"""Rsp-Stairs-v2: up and down the stair set, continuing from Rsp-Flat-v2.

References:
  Rudin et al. 2021, "Learning to Walk in Minutes Using Massively Parallel Deep RL"
    (legged_gym; Isaac Lab's rough / stairs tasks): stairs are learned from velocity
    tracking alone with a terrain curriculum that promotes robots that walk far enough
    and demotes those that do not. No climbing reward.
  Isaac Lab Spot flat task: the reward set and gait shaping (walk_v2.py), kept unchanged
    here so the flat gait carries over.
  Lee et al. 2020, "Learning Quadrupedal Locomotion over Challenging Terrain": a blind
    policy on proprioceptive history can handle steps; here the critic additionally sees
    a height scan (asymmetric actor-critic), the actor stays blind like the real robot.

Changes from Rsp-Flat-v2 and why:
  terrain      the real stair-set geometry (4 risers up, 0.6 m landing, 4 down), riser
               10-50 mm over 10 curriculum rows; plus the same set 2 m wide and flat
               ground (stairs_v1.set_terrain, 70/15/15)
  curriculum   promote after 2.9 m forward (the whole set, so descending is required),
               demote when the robot fell or moved less than 0.48 m (terrain_levels_hexapod)
  command      along the set: heading target 0 with centre-line pursuit in 70 % of envs
               (mdp_v1.CenterlineVelocityCommand), vx 0.10-0.22 m/s; on the real robot the
               heading comes from an IMU heading hold
  episode      40 s (0.10 m/s x 40 s = 4 m)
  staying on   lateral offset beyond 3 cm penalised, sideways speed penalised, 0.25 m off
  the set      the centre line ends the episode (the v1 side-exit design, mdp_v1)
  orientation  base_orientation -3 -> -1: walking down a 50 mm riser tilts the base
"""
import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass
from rospider_rl import mdp_hex

from . import mdp_v1
from .stairs_v1 import _f, set_terrain
from .walk_v2 import RspFlatV2EnvCfg

CMD = {"command_name": "base_velocity"}


@configclass
class RspStairsV2EnvCfg(RspFlatV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = _f("RSP_EPISODE_S", 40.0)
        self.scene.env_spacing = 2.5
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = set_terrain()
        self.scene.terrain.terrain_generator.curriculum = True
        self.scene.terrain.max_init_terrain_level = 2
        self.curriculum.terrain_levels = CurrTerm(func=mdp_hex.terrain_levels_hexapod, params={
            "asset_cfg": SceneEntityCfg("robot"), "promote_fraction": _f("RSP_PROMOTE", 0.72),
            "demote_fraction": 0.12})

        self.commands.base_velocity = mdp_v1.CenterlineVelocityCommandCfg(
            asset_name="robot", resampling_time_range=(self.episode_length_s, self.episode_length_s),
            rel_standing_envs=0.0, rel_heading_envs=1.0, heading_command=True, heading_control_stiffness=1.0,
            debug_vis=False, pursuit_fraction=_f("RSP_PURSUIT", 0.7), lookahead=0.5, max_correction=0.35,
            ranges=mdp_v1.CenterlineVelocityCommandCfg.Ranges(
                lin_vel_x=(0.10, 0.22), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0)))
        self.events.reset_base.params["pose_range"] = {"x": (-0.25, 0.25), "y": (-0.06, 0.06), "yaw": (-0.3, 0.3)}

        # observations unchanged from the flat stage so its checkpoint loads; the critic's
        # height scan already shows the set edges

        r = self.rewards
        r.base_orientation.weight = -1.0
        # foot clearance: Spot's std 0.01 is for a 0.1 m target on long legs. With the 0.08 m
        # target it saturated near 0 (exp(-4) when the foot is not lifted: 5 % of its maximum in
        # cur56 round 1), so it gave no "lift a bit more" signal. std 0.02 gives 0.38 at no lift,
        # 0.79 at half the target, 1 at the target; weight 0.5 -> 2 so it counts next to gait 10.
        r.foot_clearance.params["std"] = _f("RSP_CLEAR_STD", 0.02)
        r.foot_clearance.weight = _f("RSP_CLEAR_W", 2.0)
        r.lateral_offset = RewTerm(func=mdp_v1.lateral_offset, weight=_f("RSP_LATERAL_W", -20.0),
                                   params={**CMD, "deadband": 0.03})
        r.lateral_speed = RewTerm(func=mdp_v1.lateral_speed, weight=_f("RSP_LATSPEED_W", -2.0), params=CMD)
        limit = _f("RSP_OFFCOURSE", 0.25)
        self.terminations.off_course = (DoneTerm(func=mdp_v1.off_course, params={**CMD, "limit": limit})
                                        if limit > 0 else None)
        self.terminations.base_tilted.params["limit_angle"] = math.radians(70.0)


@configclass
class RspStairsV2EnvCfg_PLAY(RspStairsV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
