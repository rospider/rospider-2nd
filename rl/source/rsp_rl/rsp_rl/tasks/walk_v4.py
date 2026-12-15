"""Rsp-Mixed-v4: one walking policy for flat ground, rough ground, slopes and the stair set.

Why (docs/design/final-plan.md section 6, decided 2026-11-14): the demonstration route has flat
floor, a rough patch and the 56 mm stair set, and Nav2 drives the robot through one cmd_vel
interface. The stair policy (v3V2, 18 Hz) crossed the set in 95 % of runs but had been trained
on the set alone with forward commands: it forgot walking backward and sideways (-0.013 m/s for
a -0.10 command, 0.014 for 0.08) and never saw rough ground.

Same robot, action (tripod prior + 0.5 rad residual), observations and rewards as
Rsp-Stairs-v3V, so its checkpoints load. What changes:

  terrain   columns by share RSP_V4_MIX "set,wide,rough,slope,flat" [0.35,0.10,0.25,0.10,0.20]:
              set / wide   the stair set, 0.6 m and 2 m wide, riser RSP_RISER (10-60 mm)
              boxes        random boxes 0.15 m wide, each +-h with h 5 mm .. RSP_ROUGH_H [30 mm]
                           over the 10 curriculum rows (neighbouring boxes differ by up to 2 h)
              noise        height noise 0-20 mm on a 0.1 m grid (no difficulty scaling)
              slope up / down   0 .. RSP_SLOPE [0.21 = 12 deg]
              flat
  command   per environment by its terrain column (MixedVelocityCommand):
              set / wide   along the set, heading hold with centre-line pursuit (as v3)
              rough, slope forward 0.08-0.22 m/s with a small sideways part, heading hold to +x
              flat         any direction: vx -0.10..0.22, vy +-0.08, wz +-0.6, 10 % standing,
                           resampled about every 10 s
  staying on the line: lateral penalties and the off-course termination apply on the set only
  curriculum as v2/v3: promote after 2.9 m from the origin, demote on a fall or under 0.48 m.
            On flat columns the level has no effect.

Not in this version (they change the observation layout, so no warm start): a per-cell
"seen" flag for the front map, and joint readings older than one tick.
"""
from __future__ import annotations

import os
from collections.abc import Sequence

import isaaclab.terrains as terrain_gen
import numpy as np
import torch
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from rospider_rl.terrains import STEP_WIDTH, TERRAIN_SIZE, RospiderSetStairsCfg

from . import mdp_v1
from .walk_v3 import RspStairsV3VEnvCfg, _f

CMD = {"command_name": "base_velocity"}
SET_KINDS = ("set", "wide")
PLAN_DRAW, PLAN_BACK, PLAN_TURN, PLAN_AFTER_TURN, PLAN_DONE = 0, 1, 2, 3, 4   # MixedVelocityCommand._set_plan


def mixed_terrain(mix: str | None = None, rows: int = 10, cols: int = 20) -> TerrainGeneratorCfg:
    p_set, p_wide, p_rough, p_slope, p_flat = (
        float(v) for v in (mix or os.environ.get("RSP_V4_MIX") or "0.35,0.10,0.25,0.10,0.20").split(","))
    rr = [float(v) for v in (os.environ.get("RSP_RISER") or "0.010,0.060").split(",")]
    riser = (rr[0], rr[-1])
    rough_h, slope = _f("RSP_ROUGH_H", 0.03), _f("RSP_SLOPE", 0.21)
    subs = {}
    if p_set > 0:
        subs["set"] = RospiderSetStairsCfg(proportion=p_set, riser_range=riser, tread=STEP_WIDTH,
                                           width=0.60, landing=0.60, layers=4)
    if p_wide > 0:
        subs["wide"] = RospiderSetStairsCfg(proportion=p_wide, riser_range=riser, tread=STEP_WIDTH,
                                            width=2.0, landing=0.60, layers=4)
    if p_rough > 0:
        subs["boxes"] = terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.6 * p_rough, grid_width=0.15, grid_height_range=(0.005, rough_h), platform_width=0.6)
        subs["noise"] = terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.4 * p_rough, noise_range=(0.0, 0.02), noise_step=0.005, downsampled_scale=0.1,
            border_width=0.25)
    if p_slope > 0:
        subs["slope_down"] = terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.5 * p_slope, slope_range=(0.0, slope), platform_width=0.6, border_width=0.25)
        subs["slope_up"] = terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.5 * p_slope, slope_range=(0.0, slope), platform_width=0.6, border_width=0.25,
            inverted=True)
    if p_flat > 0:
        subs["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=p_flat)
    return TerrainGeneratorCfg(
        size=(TERRAIN_SIZE, TERRAIN_SIZE), border_width=20.0, num_rows=rows, num_cols=cols,
        horizontal_scale=0.05, vertical_scale=0.005, slope_threshold=0.75,
        use_cache=False, curriculum=True, sub_terrains=subs)


def column_kinds(gen: TerrainGeneratorCfg) -> list[str]:
    """Sub-terrain name of every column, as TerrainGenerator._generate_curriculum_terrains assigns them."""
    names = list(gen.sub_terrains)
    p = np.array([gen.sub_terrains[n].proportion for n in names], dtype=float)
    cum = np.cumsum(p / p.sum())
    return [names[int(np.min(np.where(c / gen.num_cols + 0.001 < cum)[0]))] for c in range(gen.num_cols)]


class MixedVelocityCommand(mdp_v1.CenterlineVelocityCommand):
    cfg: "MixedVelocityCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        ter = env.scene.terrain
        kinds = column_kinds(ter.cfg.terrain_generator)
        col_set = torch.tensor([k in SET_KINDS for k in kinds], device=self.device)
        col_flat = torch.tensor([k == "flat" for k in kinds], device=self.device)
        self.is_set_env = col_set[ter.terrain_types]
        self.is_flat_env = col_flat[ter.terrain_types]
        self.plan = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)   # _set_plan

    def reset(self, env_ids: Sequence[int] | None = None):
        # every episode draws its own plan; a robot that ended its episode before a planned switch
        # must not start the next one with it
        self.plan[slice(None) if env_ids is None else env_ids] = PLAN_DRAW
        return super().reset(env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)          # set-style command for everyone first
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        c = self.cfg
        free = ids[~self.is_set_env[ids]]
        if len(free):
            self.is_pursuit_env[free] = False        # heading hold to +x, no centre line to return to
            self.vel_command_b[free, 1] = torch.empty(len(free), device=self.device).uniform_(-c.free_vy, c.free_vy)
        flat = ids[self.is_flat_env[ids]]
        if len(flat):
            u = lambda lo, hi: torch.empty(len(flat), device=self.device).uniform_(lo, hi)  # noqa: E731
            self.vel_command_b[flat, 0] = u(*c.flat_vx)
            self.vel_command_b[flat, 1] = u(*c.flat_vy)
            self.vel_command_b[flat, 2] = u(*c.flat_wz)
            self.is_heading_env[flat] = False
            self.is_standing_env[flat] = torch.rand(len(flat), device=self.device) < c.flat_standing
            self.time_left[flat] = u(*c.flat_resample_s)
            if c.flat_modes:
                # v5 (docs/design/v5-plan.md C1): the uniform draw above gives a backward command to
                # about 6 % of all environments and a pure sideways one to none. Draw the kind of
                # command first: forward, backward, sideways, turn, mixed (the uniform draw), stand.
                m = torch.multinomial(torch.tensor(c.flat_modes, device=self.device), len(flat), replacement=True)
                sgn = lambda: torch.where(torch.rand(len(flat), device=self.device) < 0.5, -1.0, 1.0)  # noqa: E731
                v = self.vel_command_b[flat].clone()
                pure = m < 4
                v[pure] = 0.0
                v[:, 0] = torch.where(m == 0, u(0.05, c.flat_vx[1]), v[:, 0])
                v[:, 0] = torch.where(m == 1, u(c.flat_vx[0], -0.04), v[:, 0])
                v[:, 1] = torch.where(m == 2, u(0.03, c.flat_vy[1]) * sgn(), v[:, 1])
                v[:, 2] = torch.where(m == 3, u(0.2, c.flat_wz[1]) * sgn(), v[:, 2])
                self.vel_command_b[flat] = v
                self.is_standing_env[flat] = m == 5
        if c.set_back > 0.0 or c.set_turn > 0.0:
            self._set_plan(ids[~self.is_flat_env[ids]])

    def _set_plan(self, ids: torch.Tensor):
        """12/13: on the stair set and the rough columns the command was forward with a heading hold for
        the whole episode, so walking backward and turning were only ever learned on flat ground. The
        stair gait did not walk backward on the robot (user: "후진도 학습시켜봐", then "후진도 가능하게 하고
        좌우 회전도 가능해야해"). Each episode on those columns draws a plan:
          set_back   walk forward for set_back_after s (partway up the set), then backward for the rest
                     of the episode, still facing up the set: backing down the steps
          set_turn   walk forward for set_back_after s, turn on the spot at +-set_turn_wz for
                     set_turn_s s, then forward again with the heading hold, which turns the robot
                     back to facing up the set
          otherwise  forward for the whole episode, as before
        No centre-line pursuit while backing or turning (it assumes forward motion); the lateral offset
        penalty and off_course still apply."""
        if not len(ids):
            return
        c = self.cfg
        u = lambda n, lo, hi: torch.empty(n, device=self.device).uniform_(lo, hi)  # noqa: E731
        p = self.plan[ids]
        b = ids[p == PLAN_BACK]
        if len(b):
            self.vel_command_b[b, 0] = u(len(b), *c.set_back_vx)
            self.vel_command_b[b, 1:] = 0.0
            self.is_pursuit_env[b] = False
            self.is_standing_env[b] = False
            self.plan[b] = PLAN_DONE
            self.time_left[b] = 1.0e4                 # backward until the episode ends
        t = ids[p == PLAN_TURN]
        if len(t):
            sgn = torch.where(torch.rand(len(t), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[t, :2] = 0.0
            self.vel_command_b[t, 2] = u(len(t), *c.set_turn_wz) * sgn
            self.is_heading_env[t] = False             # the yaw rate itself is the command
            self.is_pursuit_env[t] = False
            self.is_standing_env[t] = False
            self.plan[t] = PLAN_AFTER_TURN
            self.time_left[t] = u(len(t), *c.set_turn_s)
        a = ids[p == PLAN_AFTER_TURN]                 # the forward command drawn above, heading hold to +x
        if len(a):
            self.plan[a] = PLAN_DONE
            self.time_left[a] = 1.0e4
        d = ids[p == PLAN_DRAW]
        if len(d):
            r = torch.rand(len(d), device=self.device)
            back = r < c.set_back
            turn = ~back & (r < c.set_back + c.set_turn)
            self.plan[d] = torch.where(back, PLAN_BACK, torch.where(turn, PLAN_TURN, PLAN_DONE))
            ev = d[back | turn]
            self.time_left[ev] = u(len(ev), *c.set_back_after)


@configclass
class MixedVelocityCommandCfg(mdp_v1.CenterlineVelocityCommandCfg):
    class_type: type = MixedVelocityCommand
    free_vy: float = 0.04
    flat_vx: tuple[float, float] = (-0.10, 0.22)
    flat_vy: tuple[float, float] = (-0.08, 0.08)
    flat_wz: tuple[float, float] = (-0.6, 0.6)
    flat_standing: float = 0.1
    flat_resample_s: tuple[float, float] = (8.0, 12.0)
    # shares of forward, backward, sideways, turn, mixed, stand on flat columns; None = uniform draw (v4)
    flat_modes: tuple | None = None
    # share of stair-set and rough-column episodes that turn to backward after set_back_after seconds
    # (_set_plan); 0 = forward only, as every run before 12/13
    set_back: float = 0.0
    set_back_vx: tuple[float, float] = (-0.10, -0.04)
    set_back_after: tuple[float, float] = (8.0, 25.0)   # forward time before a backward or turn plan
    # share that turns on the spot partway (_set_plan); 0 = no turning on those columns, as before 12/13
    set_turn: float = 0.0
    set_turn_wz: tuple[float, float] = (0.15, 0.40)     # |yaw rate| [rad/s]
    set_turn_s: tuple[float, float] = (2.0, 4.0)


def _on_set(env, command_name: str) -> torch.Tensor:
    return env.command_manager.get_term(command_name).is_set_env


def lateral_offset_set(env, deadband: float = 0.03, command_name: str = "base_velocity") -> torch.Tensor:
    return mdp_v1.lateral_offset(env, deadband, command_name) * _on_set(env, command_name)


def lateral_speed_set(env, command_name: str = "base_velocity") -> torch.Tensor:
    return mdp_v1.lateral_speed(env, command_name) * _on_set(env, command_name)


def off_course_set(env, limit: float = 0.25, command_name: str = "base_velocity") -> torch.Tensor:
    return mdp_v1.off_course(env, limit, command_name) & _on_set(env, command_name)


@configclass
class RspMixedV4EnvCfg(RspStairsV3VEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = mixed_terrain()
        old = self.commands.base_velocity
        self.commands.base_velocity = MixedVelocityCommandCfg(
            asset_name=old.asset_name, resampling_time_range=old.resampling_time_range,
            rel_standing_envs=0.0, rel_heading_envs=1.0, heading_command=True,
            heading_control_stiffness=old.heading_control_stiffness, debug_vis=False,
            pursuit_fraction=old.pursuit_fraction, lookahead=old.lookahead, max_correction=old.max_correction,
            ranges=MixedVelocityCommandCfg.Ranges(
                lin_vel_x=(0.08, 0.22), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.6, 0.6), heading=(0.0, 0.0)))
        r = self.rewards
        r.lateral_offset = RewTerm(func=lateral_offset_set, weight=r.lateral_offset.weight,
                                   params={**CMD, "deadband": 0.03})
        r.lateral_speed = RewTerm(func=lateral_speed_set, weight=r.lateral_speed.weight, params=CMD)
        if self.terminations.off_course is not None:
            self.terminations.off_course = DoneTerm(
                func=off_course_set, params={**CMD, "limit": self.terminations.off_course.params["limit"]})


@configclass
class RspMixedV4EnvCfg_PLAY(RspMixedV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None
