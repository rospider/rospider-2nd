"""Rsp-Stairs-Directed-v0: rospider-rl's stair-set task with a fixed travel direction.

rospider-rl's Rospider-Stairs-v0 samples the heading target and the start yaw over
+-pi, so on the 0.60 m wide set most episodes walk somewhere other than along it.
Measured with rl/scripts/eval_set.py on 2026-11-08: about 90 % of robots left the set
sideways on the ascent, with or without heading hold.

Changes, all on top of the unmodified rospider-rl config (RS_* settings still apply):
  command      heading target = +x (along the set), yaw rate = k x heading error,
               no sideways velocity command
  start yaw    +-RSP_RESET_YAW instead of +-pi
  rewards      progress_heading  distance made along the set (also pays the descent)
               heading_align     facing along the set
               lateral_offset    distance from the centre line beyond 5 cm (penalty)
  termination  off_course        base more than RSP_OFFCOURSE m from the centre line

Settings (environment variables, defaults in brackets):
  RSP_HEADING_K [1.0]  RSP_RESET_YAW [0.3]  RSP_PROGRESS_W [4.0]  RSP_HEADING_W [0.5]
  RSP_LATERAL_W [-10.0]  RSP_LATERAL_DB [0.05]  RSP_OFFCOURSE [0.35, 0 = off]
Observation and action spaces are unchanged, so Rospider-Stairs-v0 checkpoints resume.
"""
import os

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from rospider_rl.rospider_env_cfg import RospiderStairsEnvCfg

from . import mdp


def _f(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


@configclass
class RspStairsDirectedEnvCfg(RospiderStairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        c = self.commands.base_velocity
        c.heading_command = True
        c.rel_heading_envs = 1.0
        c.heading_control_stiffness = _f("RSP_HEADING_K", 1.0)
        c.ranges.heading = (0.0, 0.0)
        c.ranges.lin_vel_y = (0.0, 0.0)
        c.ranges.ang_vel_z = (-0.5, 0.5)

        yaw = _f("RSP_RESET_YAW", 0.3)
        pose = dict(self.events.reset_base.params["pose_range"])
        pose["yaw"] = (-yaw, yaw)
        self.events.reset_base.params["pose_range"] = pose

        cmd = {"command_name": "base_velocity"}
        self.rewards.progress_heading = RewTerm(
            func=mdp.progress_along_heading, weight=_f("RSP_PROGRESS_W", 4.0), params=cmd)
        self.rewards.heading_align = RewTerm(
            func=mdp.heading_alignment, weight=_f("RSP_HEADING_W", 0.5), params={**cmd, "std": 0.25})
        self.rewards.lateral_offset = RewTerm(
            func=mdp.lateral_offset, weight=_f("RSP_LATERAL_W", -10.0),
            params={**cmd, "deadband": _f("RSP_LATERAL_DB", 0.05)})
        limit = _f("RSP_OFFCOURSE", 0.35)
        if limit > 0:
            self.terminations.off_course = DoneTerm(func=mdp.off_course, params={**cmd, "limit": limit})
