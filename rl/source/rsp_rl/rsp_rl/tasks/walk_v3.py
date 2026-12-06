"""Rsp-Flat-v3 / Rsp-Stairs-v3: tripod gait prior + learned residual (v2 rewards and terrain).

Why (docs/design/stairs-training.md section 12): a hexapod standing on six legs is stable, so
PPO from scratch learns to stand. Every v1 policy and the v2 stair rounds stopped at the riser.
The earlier rospider repository (local/archive/rospider, r43-r48) climbed 10.7 / 16.6 / 19 cm
steps with a hand-made tripod gait prior and a residual of 0.5 rad on top, plus the gait phase
in the observation; the public hexapod RL repositories it surveyed (ShauryaSen/hexapod-locomotion,
psu-LiBR, chenpeiting/spider) and Lee et al. 2020 do the same. On this model a plain open-loop
tripod gait already crosses the set at 10-25 mm and reaches the top at 50 mm
(rl/scripts/gait_probe.py), so the prior starts the policy with climbing experience.

Prior (per environment phase, 1 Hz, advanced only while a motion is commanded):
  tripod A = LF, RM, LR at phase 0, tripod B = RF, LM, RR at phase pi
  swing half (sin > 0): femur and tibia lift the foot (sin profile); coxa follows -cos, so the
  foot moves forward in the air and backward on the ground; the coxa amplitude follows the
  commanded speed of that side (vx -+ wz * half width), as in the earlier repository.
  Joint signs were measured on this model, not assumed (gait_probe.py, 11/09):
    femur +: foot up (both sides); tibia +: foot up; coxa: left - / right + moves the foot forward
The policy output a in [-1, 1] adds 0.5 a rad on top: target = stance + prior + 0.5 a.

Sideways part (11/16, docs/design/v5-plan.md step B; RSP_PRIOR_VY = gain, 0 = off = the prior
above, unchanged): the prior above has no vy term, so a sideways command stepped in place and
the residual made all of the sideways motion (63-75 % of the command in v4). With the gain on,
each foot also moves along the body's y axis by -cos(phase) * A_y, A_y = gain * vy * 0.25 s
(half of the distance the body covers in one 0.5 s stance), clipped to lat_max. The joint
change for that comes from the leg Jacobian in the stance (leg_kin.lateral_coefficients). With
vy = 0 the prior is the same as before, so the stair and forward behaviour is untouched and
v4 checkpoints continue.
"""
from __future__ import annotations

import math
import os

import torch
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs import mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from .stairs_v2 import RspStairsV2EnvCfg
from .walk_v2 import RspFlatV2EnvCfg


def _f(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


TRIPOD_PHASE = {"LF": 0.0, "RM": 0.0, "LR": 0.0, "RF": math.pi, "LM": math.pi, "RR": math.pi}
SIDE = {"LF": 1.0, "LM": 1.0, "LR": 1.0, "RF": -1.0, "RM": -1.0, "RR": -1.0}
COXA_FORWARD = {"L": -1.0, "R": 1.0}   # measured (gait_probe.py SIGN coxa_LM -, coxa_RM +)
FEMUR_UP, TIBIA_UP = 1.0, 1.0          # measured (SIGN femur +, tibla dz + on both sides)


class ResidualTripodAction(JointPositionAction):
    cfg: "ResidualTripodActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = len(self._joint_names)
        dev = self.device
        self.phase = torch.rand(self.num_envs, device=dev) * 2 * math.pi
        self._leg_phase = torch.zeros(n, device=dev)
        self._side = torch.zeros(n, device=dev)
        self._fwd = torch.zeros(n, device=dev)
        self._coxa = torch.zeros(n, device=dev)
        self._femur = torch.zeros(n, device=dev)
        self._tibia = torch.zeros(n, device=dev)
        for i, name in enumerate(self._joint_names):
            part, leg, _ = name.split("_")
            self._leg_phase[i] = TRIPOD_PHASE[leg]
            self._side[i] = SIDE[leg]
            self._fwd[i] = COXA_FORWARD[leg[0]]
            self._coxa[i] = float(part == "coxa")
            self._femur[i] = float(part == "femur")
            self._tibia[i] = float(part == "tibla")
        self.prior = torch.zeros(self.num_envs, n, device=dev)
        self._lat = torch.zeros(n, device=dev)        # joint change per metre of sideways foot motion
        if cfg.lat_gain > 0:
            for i, name in enumerate(self._joint_names):
                self._lat[i] = cfg.lat_coef[name]
        # Action latency (11/10): the real bus servos get their target over a serial bus, some
        # tens of ms after the policy step. RSP_ACT_DELAY = d: each episode applies the target of
        # 0..d policy steps (20 ms each) ago, drawn per environment at reset. 0 = no delay.
        self._delay_max = int(_f("RSP_ACT_DELAY", 0))
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=dev)
        self._hist = torch.zeros(self._delay_max + 1, self.num_envs, n, device=dev)
        self._env_idx = torch.arange(self.num_envs, device=dev)
        # Incremental residual (11/10, user request): RSP_ACT_INC = k > 0 makes the policy output a
        # change of the residual, res_t = clip(res_{t-1} + k a_t, +-RSP_ACT_INC_MAX), target =
        # stance + prior + res_t. It integrates on the previous residual, not on the measured joint
        # angle (v1's incremental action stalled when a blocked foot stopped the joint). The
        # residual is observed (residual_state) so the policy knows where it is.
        # Servo update rate (11/10, user: the real bus runs at 18 Hz, not 50 Hz). RSP_CTRL_HZ = f > 0:
        # the joint target sent to the servos changes only every 1/f s (zero-order hold); the
        # policy still runs every step. 0 = every policy step.
        self.ctrl_hz = _f("RSP_CTRL_HZ", 0.0)
        self._t_acc = torch.zeros(self.num_envs, device=dev)
        self._held = None
        self._fresh_hold = torch.ones(self.num_envs, dtype=torch.bool, device=dev)
        self.inc = _f("RSP_ACT_INC", 0.0)
        self.inc_max = _f("RSP_ACT_INC_MAX", 0.5)
        self.res = torch.zeros(self.num_envs, n, device=dev)
        # Servo move time (11/14): the bus servos take a position and a move time, and the bridge
        # sends move time = one policy tick, so the servo's own target ramps linearly to the new
        # position over the tick instead of jumping. RSP_SERVO_RAMP=1 reproduces that: the PD
        # target is interpolated over the physics steps of one policy step. Not yet compared with
        # the real servo (docs/design/final-plan.md 6.5).
        self.ramp = _f("RSP_SERVO_RAMP", 0.0) > 0
        self._ramp_from = torch.zeros(self.num_envs, n, device=dev)
        self._ramp_last = torch.zeros(self.num_envs, n, device=dev)
        self._ramp_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=dev)
        self._sub = 0
        # Servo speed (11/17): the real servos turned at 3.0-3.6 rad/s without load, not the 5.82 of
        # the data sheet, and followed the walking commands 50-120 ms late (docs/experiments/
        # 2026-11-17-robot-readonly-measurement.md 14, 16.1). RSP_SERVO_VEL="lo,hi" [rad/s]: the PD
        # target moves toward the commanded position at most at a speed drawn per environment at
        # reset from that range, as a position servo with a speed cap does. "0,0" = off (the target
        # jumps or ramps as before; only the simulator's joint velocity limit of 5.82 applies).
        lo, hi = (float(v) for v in (os.environ.get("RSP_SERVO_VEL") or "0,0").split(","))
        self._svel = (lo, hi)
        # Deadband and whole pulses (12/05, user: train with the robot's servo noise). The bus servos take
        # whole pulses (0.24 deg, RSP_SERVO_PULSE [rad], 0 = off) and did not move for 1-2 pulse steps
        # (deadband about 2-3 pulses, 2026-11-17 measurement 14). RSP_SERVO_DEADBAND = largest deadband
        # [rad], drawn per environment at reset from 0..that: while the joint is within it of its target the
        # servo does not push (the PD target is the joint's own position), so the joint can sag under
        # the body's weight until it is that far off.
        self._pulse = _f("RSP_SERVO_PULSE", 0.0)
        self._db_max = _f("RSP_SERVO_DEADBAND", 0.0)
        self._db = torch.zeros(self.num_envs, 1, device=dev)
        # Joints that do not follow the command (12/05, after the r1/r1n comparison: r1n lost more than r1
        # with a frozen tibia servo, and r1n/r1c more with offsets + holding deadband + 16 Hz + low friction
        # together; scratch-plan.md 6.7). Tried in r1n2, which got worse in normal conditions. All off by default:
        #   RSP_SERVO_DB_LATCH="lo,hi" [rad]  a holding deadband per environment and joint: once the target is
        #                     within the band of the joint, the target stays where the joint was (the gearbox
        #                     holds) until the command leaves the band (as eval_faults.py RSP_EVAL_DB_LATCH)
        #   RSP_JOINT_OFFSET=deg  a zero offset per environment and joint, uniform +-deg, drawn at reset
        #   RSP_DEAD_P=p      share of episodes in which one random joint holds its stance angle (no
        #                     commands reach it, as ID 1 on 11/17)
        # The policy observes the commanded joints (RSP_OBS_CMD=1), so it cannot see any of these.
        lat = [float(v) for v in (os.environ.get("RSP_SERVO_DB_LATCH") or "0,0").split(",")]
        self._latch = (lat[0], lat[1])
        self._ldb = torch.zeros(self.num_envs, n, device=dev)
        self._lhold = torch.zeros(self.num_envs, n, device=dev)
        self._lon = torch.zeros(self.num_envs, n, dtype=torch.bool, device=dev)
        self._off_max = math.radians(_f("RSP_JOINT_OFFSET", 0.0))
        self._off = torch.zeros(self.num_envs, n, device=dev)
        self._dead_p = _f("RSP_DEAD_P", 0.0)
        self._dead = torch.full((self.num_envs,), -1, dtype=torch.long, device=dev)
        self._vmax = torch.full((self.num_envs, 1), hi, device=dev)
        self._vel_last = torch.zeros(self.num_envs, n, device=dev)
        self._vel_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=dev)
        # Step rate (11/17, user: the pace should be adjustable later). RSP_CLOCK_HZ="lo,hi": the
        # clock's rate is drawn per environment at reset from that range instead of the fixed
        # cfg.freq_hz, so a policy learns to follow the clock at any rate in the range and the
        # runner can be given another rate while it runs (parameter gait_hz). "0,0" = fixed.
        lo, hi = (float(v) for v in (os.environ.get("RSP_CLOCK_HZ") or "0,0").split(","))
        self._clock_hz = (lo, hi)
        self._freq = torch.full((self.num_envs,), cfg.freq_hz, device=dev)
        # What the servo bridge was last sent: the target before the action delay. On the robot this
        # is the only joint value there is (the vendor joint states are the commanded positions,
        # and the runner uses its own last target), so the commanded-joint observation
        # (walk_scratch.commanded_joints) reads this, not the delayed target the servos act on.
        # After a reset it is the stance, as the runner starts.
        self.sent = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        # Front map blackout (11/14): RSP_SCAN_BLACKOUT = share of episodes in which the whole
        # front map reads 0 (camera off or looking elsewhere), so the policy can also walk blind.
        self._blackout_p = _f("RSP_SCAN_BLACKOUT", 0.0)
        self.scan_black = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        k = self.phase[ids].shape[0]
        self.phase[ids] = torch.rand(k, device=self.device) * 2 * math.pi
        self.res[ids] = 0.0
        self._fresh_hold[ids] = True
        self._t_acc[ids] = 0.0
        self._ramp_fresh[ids] = True
        self._vel_fresh[ids] = True
        self.sent[ids] = self._asset.data.default_joint_pos[ids][:, self._joint_ids]
        if self._clock_hz[1] > 0:
            self._freq[ids] = self._clock_hz[0] + (self._clock_hz[1] - self._clock_hz[0]) * torch.rand(k, device=self.device)
        self._vmax[ids] = self._svel[0] + (self._svel[1] - self._svel[0]) * torch.rand(k, 1, device=self.device)
        if self._db_max > 0:
            self._db[ids] = self._db_max * torch.rand(k, 1, device=self.device)
        if self._latch[1] > 0:
            self._ldb[ids] = self._latch[0] + (self._latch[1] - self._latch[0]) * torch.rand(
                k, self._ldb.shape[1], device=self.device)
            self._lon[ids] = False
        if self._off_max > 0:
            self._off[ids] = (2 * torch.rand(k, self._off.shape[1], device=self.device) - 1) * self._off_max
        if self._dead_p > 0:
            pick = torch.randint(0, self._off.shape[1], (k,), device=self.device)
            self._dead[ids] = torch.where(torch.rand(k, device=self.device) < self._dead_p, pick, -1)
        if self._blackout_p > 0:
            self.scan_black[ids] = torch.rand(k, device=self.device) < self._blackout_p
        if self._delay_max > 0:
            self._delay[ids] = torch.randint(0, self._delay_max + 1, (k,), device=self.device)
            self._fresh[ids] = True

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        if self.inc > 0:
            self.res = torch.clamp(self.res + self.inc * self._raw_actions, -self.inc_max, self.inc_max)
            self._processed_actions = self._offset + self.res
        c = self.cfg
        cmd = self._env.command_manager.get_command(c.command_name)
        vx, wz = cmd[:, 0], cmd[:, 2]
        moving = (cmd[:, :2].norm(dim=1) > c.move_threshold) | (wz.abs() > c.move_threshold)
        dt = self._env.step_dt
        self.phase = torch.where(moving, torch.remainder(self.phase + 2 * math.pi * self._freq * dt, 2 * math.pi),
                                 self.phase)
        theta = self.phase[:, None] + self._leg_phase[None, :]
        lift = torch.clamp(torch.sin(theta), min=0.0) * moving[:, None]
        speed = torch.where(self._side[None, :] > 0, (vx - wz * c.turn_half_width)[:, None],
                            (vx + wz * c.turn_half_width)[:, None])
        amp = torch.clamp(speed * c.swing_per_mps, -c.swing_max, c.swing_max) * moving[:, None]
        swing = -torch.cos(theta) * amp * self._fwd[None, :]
        self.prior = (self._coxa * swing + self._femur * FEMUR_UP * c.lift_femur * lift
                      + self._tibia * TIBIA_UP * c.lift_tibia * lift)
        if c.lat_gain > 0:
            a_y = torch.clamp(cmd[:, 1] * c.lat_gain * 0.25 / c.freq_hz, -c.lat_max, c.lat_max) * moving
            self.prior = self.prior - torch.cos(theta) * a_y[:, None] * self._lat[None, :]
        self._processed_actions = self._processed_actions + self.prior
        self.sent = self._processed_actions.clone()
        if self._delay_max > 0:
            self._hist = torch.roll(self._hist, 1, dims=0)
            self._hist[0] = self._processed_actions
            if self._fresh.any():                       # after a reset: no older targets yet
                self._hist[:, self._fresh] = self._processed_actions[self._fresh]
                self._fresh[:] = False
            self._processed_actions = self._hist[self._delay, self._env_idx]
        if self.ctrl_hz > 0:
            period = 1.0 / self.ctrl_hz
            if self._held is None:
                self._held = self._processed_actions.clone()
            self._t_acc += self._env.step_dt
            send = (self._t_acc >= period) | self._fresh_hold
            self._t_acc = torch.where(send, torch.remainder(self._t_acc, period), self._t_acc)
            self._held[send] = self._processed_actions[send]
            self._fresh_hold[:] = False
            self._processed_actions = self._held.clone()
        if self.ramp:
            self._ramp_from = torch.where(self._ramp_fresh[:, None], self._processed_actions, self._ramp_last)
            self._ramp_fresh[:] = False
            self._sub = 0

    def apply_actions(self):
        if (not self.ramp and self._svel[1] <= 0 and self._pulse <= 0 and self._db_max <= 0 and self._latch[1] <= 0
                and self._off_max <= 0 and self._dead_p <= 0):
            return super().apply_actions()
        target = self._processed_actions
        if self.ramp:
            n = self._env.cfg.decimation
            self._sub = min(self._sub + 1, n)
            self._ramp_last = self._ramp_from + (self._processed_actions - self._ramp_from) * (self._sub / n)
            target = self._ramp_last
        if self._svel[1] > 0:
            self._vel_last = torch.where(self._vel_fresh[:, None], target, self._vel_last)
            self._vel_fresh[:] = False
            step = self._vmax * self._env.physics_dt
            target = self._vel_last + torch.maximum(torch.minimum(target - self._vel_last, step), -step)
            self._vel_last = target
        if self._pulse > 0:
            target = torch.round(target / self._pulse) * self._pulse
        if self._db_max > 0:
            pos = self._asset.data.joint_pos[:, self._joint_ids]
            target = torch.where((target - pos).abs() < self._db, pos, target)
        if self._off_max > 0:
            target = target + self._off
        if self._latch[1] > 0:
            pos = self._asset.data.joint_pos[:, self._joint_ids]
            in_band = (target - pos).abs() < self._ldb
            start = in_band & ~self._lon
            self._lhold = torch.where(start, pos, self._lhold)
            self._lon = torch.where(self._lon, (target - self._lhold).abs() <= self._ldb, in_band)
            target = torch.where(self._lon, self._lhold, target)
        if self._dead_p > 0:
            rows = (self._dead >= 0).nonzero(as_tuple=True)[0]
            if rows.numel():
                stance = self._asset.data.default_joint_pos[:, self._joint_ids]
                target = target.clone()
                target[rows, self._dead[rows]] = stance[rows, self._dead[rows]]
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)

    def phase_obs(self) -> torch.Tensor:
        return torch.stack((torch.sin(self.phase), torch.cos(self.phase)), dim=-1)


@configclass
class ResidualTripodActionCfg(JointPositionActionCfg):
    class_type: type = ResidualTripodAction
    command_name: str = "base_velocity"
    freq_hz: float = 1.0
    # femur 0.6 alone reached the top at 50 mm in gait_probe; 56 mm needs more, so the tibia helps
    lift_femur: float = 0.5
    lift_tibia: float = 0.3
    # gait_probe: coxa +-0.3 rad at 1 Hz walked about 0.14 m/s
    swing_per_mps: float = 2.0
    swing_max: float = 0.4
    turn_half_width: float = 0.25
    move_threshold: float = 0.03
    # sideways part: gain on the kinematic foot amplitude vy / (4 freq); 0 = off
    lat_gain: float = 0.0
    lat_max: float = 0.03                      # largest sideways foot amplitude [m]
    lat_coef: dict = {}                        # joint name -> rad per m (leg_kin.lateral_coefficients)


def gait_phase_obs(env, action_name: str = "joint_pos") -> torch.Tensor:
    return env.action_manager.get_term(action_name).phase_obs()


def residual_state_obs(env, action_name: str = "joint_pos") -> torch.Tensor:
    return env.action_manager.get_term(action_name).res


def residual_state_l2(env, action_name: str = "joint_pos") -> torch.Tensor:
    return env.action_manager.get_term(action_name).res.square().sum(dim=1)


def _lat_coef() -> dict:
    from .leg_kin import lateral_coefficients
    from .walk_asset import REPO, STANCE
    return lateral_coefficients(REPO / "src/rsp_description/urdf/rospider_walk.urdf", STANCE)


def _apply_v3(cfg):
    cfg.actions.joint_pos = ResidualTripodActionCfg(
        asset_name="robot", joint_names=[".*_joint"], scale=_f("RSP_RESIDUAL", 0.5), use_default_offset=True,
        lift_femur=_f("RSP_LIFT_FEMUR", 0.5), lift_tibia=_f("RSP_LIFT_TIBIA", 0.3),
        lat_gain=_f("RSP_PRIOR_VY", 0.0), lat_coef=_lat_coef() if _f("RSP_PRIOR_VY", 0.0) > 0 else {})
    cfg.observations.policy.gait_phase = ObsTerm(func=gait_phase_obs)
    cfg.observations.critic.gait_phase = ObsTerm(func=gait_phase_obs)
    # the prior already sets the tripod timing; Spot's gait reward stays as a weak shaping term
    cfg.rewards.gait.weight = _f("RSP_GAIT_W", 2.0)
    # Spot's joint position penalty pulls toward the stance, i.e. against the prior; the residual
    # is what should stay small, so penalise the action instead
    cfg.rewards.joint_pos.weight = 0.0
    cfg.rewards.residual_l2 = RewTerm(func=mdp.action_l2, weight=_f("RSP_RESIDUAL_W", -0.05))
    if _f("RSP_ACT_INC", 0.0) > 0:
        # incremental: a is now the residual's change; keep "small residual" on the residual itself
        # (absolute: residual = 0.5 a, so -0.05 |a|^2 = -0.2 |residual|^2)
        cfg.rewards.residual_l2 = RewTerm(func=residual_state_l2, weight=4.0 * _f("RSP_RESIDUAL_W", -0.05))
        cfg.observations.policy.residual_state = ObsTerm(func=residual_state_obs)
        cfg.observations.critic.residual_state = ObsTerm(func=residual_state_obs)


@configclass
class RspFlatV3EnvCfg(RspFlatV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_v3(self)


@configclass
class RspFlatV3EnvCfg_PLAY(RspFlatV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None


# ---- body contact (11/10): the v3 stair rounds crossed 56 mm but 57-66 % of the robots
# touched a step with the body on the way (eval_set.py "fell"). Nothing in training discouraged
# it: base_too_low ends an episode only when the body is below the feet, and off_feet_support
# covers the legs. A dragged body scrapes or catches on the real set, so it is penalised here,
# measured as the evaluation measures it (base_link force from the terrain mesh only; the plain
# sensor also reports the legs pressing on the body). Off by default (RSP_BODY_W=0) so that runs
# started before this change are unchanged.

def body_ground_contact(env, sensor_cfg, threshold: float = 0.5) -> torch.Tensor:
    """1 while base_link touches the terrain (negative weight)."""
    f = env.scene.sensors[sensor_cfg.name].data.force_matrix_w      # (N, 1, M, 3)
    return (f.norm(dim=-1).amax(dim=(1, 2)) > threshold).float()


def _apply_body_contact(cfg):
    w = _f("RSP_BODY_W", 0.0)
    if w == 0.0:
        return
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.sensors import ContactSensorCfg
    cfg.scene.body_ground = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base_link", history_length=1,
                                             filter_prim_paths_expr=["/World/ground/terrain/mesh"])
    cfg.rewards.body_contact = RewTerm(func=body_ground_contact, weight=w,
                                       params={"sensor_cfg": SceneEntityCfg("body_ground")})


# Underside of base_link in its own frame (base_link.STL bounds: x -0.101..0.122, y +-0.084, bottom z = -0.0015).
BELLY = {"x": (-0.101, 0.122), "y": 0.084}


def belly_clearance(env, sensor_name: str = "belly_scanner") -> torch.Tensor:
    """Smallest distance [m] from the underside of the body to the terrain below it, measured along
    the body's own z axis. Rays go straight down on a 2.5 cm grid; a hit counts when it lies under
    the body's footprint in the body frame. Standing on flat ground it is the body height (0.068 m).
    A step edge under a pitched body is seen to within the grid spacing."""
    from isaaclab.utils import math as m
    rot = getattr(m, "quat_apply_inverse", None) or m.quat_rotate_inverse
    hits = env.scene.sensors[sensor_name].data.ray_hits_w                 # (N, R, 3)
    a = env.scene["robot"]
    rel = hits - a.data.root_pos_w[:, None, :]
    q = a.data.root_quat_w[:, None, :].expand(-1, hits.shape[1], -1)
    b = rot(q.reshape(-1, 4), rel.reshape(-1, 3)).reshape(hits.shape)
    under = (b[..., 0] > BELLY["x"][0]) & (b[..., 0] < BELLY["x"][1]) & (b[..., 1].abs() < BELLY["y"])
    clear = torch.where(under & torch.isfinite(b[..., 2]), -b[..., 2], torch.full_like(b[..., 2], 1.0))
    return clear.amin(dim=1)


def body_clearance_low(env, minimum: float) -> torch.Tensor:
    """How far the body's underside is closer than `minimum` to the terrain, as a share of it
    (0 at `minimum` and above, 1 at contact). Negative weight."""
    return ((minimum - belly_clearance(env)) / minimum).clamp(0.0, 1.0)


def _apply_body_clearance(cfg):
    """RSP_CLEAR_W (weight, negative) and RSP_CLEAR_MIN [m, default 0.03]. Why (11/23): the body-contact
    penalty pays only at the touch itself, 0.1-0.4 % of the time, and three rounds at -100 (f10-f12)
    left 18 cm stairs at 20-45 % of robots touching. This term already pays as the body comes near.
    RSP_CLEAR_SENSOR=1 adds the sensor without the reward (evaluation)."""
    w = _f("RSP_CLEAR_W", 0.0)
    if w == 0.0 and not os.environ.get("RSP_CLEAR_SENSOR"):
        return
    from isaaclab.sensors import RayCasterCfg, patterns
    cx = (BELLY["x"][0] + BELLY["x"][1]) / 2
    cfg.scene.belly_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link", offset=RayCasterCfg.OffsetCfg(pos=(cx, 0.0, 20.0)),
        ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.025, size=[0.25, 0.10]),
        debug_vis=False, mesh_prim_paths=["/World/ground"])
    cfg.scene.belly_scanner.update_period = cfg.decimation * cfg.sim.dt
    if w != 0.0:
        cfg.rewards.body_clearance = RewTerm(func=body_clearance_low, weight=w,
                                             params={"minimum": _f("RSP_CLEAR_MIN", 0.03)})


@configclass
class RspStairsV3EnvCfg(RspStairsV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_v3(self)
        _apply_body_contact(self)


@configclass
class RspStairsV3EnvCfg_PLAY(RspStairsV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.actuator_gains = None


# ---- v3V: the policy also sees a height map in front of the body (depth camera) -------------
#
# Earlier rospider r45 (16.6 cm steps) and the ANYmal / Spot stair policies see the terrain
# ahead. On the real robot the map comes from the depth camera on the arm (/depth_cam/*): depth
# points -> base frame -> highest point per cell. The grid here is what that node must produce:
# 9 x 9 cells, 5 cm apart, x 0.10 .. 0.50 m ahead of base_link, y -0.20 .. 0.20 m, value =
# base_link height - terrain height - 0.077 m (0 on flat ground in the stance), clipped to
# +-0.3 m. Noise +-1 cm per cell and a whole-map offset of +-1 cm are added in training; cells
# the camera cannot see are a deployment question (to be measured on the robot).

#
# Camera coverage (11/10, tools/camera_coverage.py): from the arm the camera cannot see this
# grid. The walking arm pose looks 4 deg down and sees no cell; the official look-down pose
# (29 deg) sees x >= 0.40 m only; cells at x 0.10 lie under the front of the body (0.112 m).
# With the arm about 45-50 deg down a grid centred 0.40-0.45 m ahead is 94-100 % visible
# (depth field of view 58 x 45 to 70 x 55 deg, not yet measured). RSP_SCAN_X0 moves the grid;
# RSP_SCAN_DROP sets that share of cells, per step, to 0 (the "not seen" value of the
# deployment node, perception.FrontScan), so the policy does not rely on every cell.

FRONT_SCAN = {"x0": _f("RSP_SCAN_X0", 0.30), "size": (0.40, 0.40), "res": 0.05, "offset": 0.077}
SCAN_DROP = _f("RSP_SCAN_DROP", 0.0)
# RSP_SCAN_CAM = "x,z,pitch_deg,hfov,vfov,min_range,max_range": the depth camera in base_link
# (tools/camera_coverage.py; Aurora930 71 x 48 deg, 0.3-3 m; arm 47 deg down: 0.112,0.227,47).
# Each cell's terrain point (the ray hit) counts as seen when it lies in the camera's field of
# view and range; terrain occlusion is not modelled.
_cam = os.environ.get("RSP_SCAN_CAM")
SCAN_CAM = [float(v) for v in _cam.split(",")] if _cam else None


def _camera_sees(s) -> torch.Tensor:
    from isaaclab.utils.math import quat_apply_inverse
    cx, cz, pitch, hfov, vfov, rmin, rmax = SCAN_CAM
    n, r = s.data.ray_hits_w.shape[:2]
    q = s.data.quat_w.unsqueeze(1).expand(n, r, 4).reshape(-1, 4)
    v = quat_apply_inverse(q, (s.data.ray_hits_w - s.data.pos_w.unsqueeze(1)).reshape(-1, 3)).reshape(n, r, 3)
    v = v - torch.tensor([cx, 0.0, cz], device=v.device)
    th = math.radians(pitch)
    zc = v[..., 0] * math.cos(th) - v[..., 2] * math.sin(th)          # along the optical axis
    xc = -v[..., 1]                                                     # image right
    yc = -v[..., 0] * math.sin(th) - v[..., 2] * math.cos(th)          # image down
    rng = v.norm(dim=-1)
    ok = (zc > 0) & (torch.atan2(xc.abs(), zc) <= math.radians(hfov / 2)) \
        & (torch.atan2(yc.abs(), zc) <= math.radians(vfov / 2)) & (rng >= rmin) & (rng <= rmax)
    return ok & torch.isfinite(rng)


def front_height_scan(env, sensor_cfg, offset: float) -> torch.Tensor:
    s = env.scene.sensors[sensor_cfg.name]
    h = s.data.pos_w[:, 2].unsqueeze(1) - s.data.ray_hits_w[..., 2] - offset
    h = torch.nan_to_num(h, nan=0.0, posinf=0.3, neginf=-0.3)
    bias = (torch.rand(h.shape[0], 1, device=h.device) * 2 - 1) * 0.01   # whole-map offset (camera mount)
    h = (h + bias).clamp(-0.3, 0.3)
    if SCAN_CAM is not None:                     # cells the real arm camera would not see -> 0
        h = torch.where(_camera_sees(s), h, torch.zeros_like(h))
    if SCAN_DROP > 0:
        h = torch.where(torch.rand_like(h) < SCAN_DROP, torch.zeros_like(h), h)
    black = getattr(env.action_manager.get_term("joint_pos"), "scan_black", None)
    if black is not None and black.any():        # RSP_SCAN_BLACKOUT episodes: no map at all
        h = torch.where(black[:, None], torch.zeros_like(h), h)
    return h


def _apply_front_scan(cfg):
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.sensors import RayCasterCfg, patterns
    from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
    cfg.scene.height_scanner_front = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(FRONT_SCAN["x0"], 0.0, 20.0)), ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=FRONT_SCAN["res"], size=list(FRONT_SCAN["size"])),
        debug_vis=False, mesh_prim_paths=["/World/ground"])
    cfg.scene.height_scanner_front.update_period = cfg.decimation * cfg.sim.dt
    cfg.observations.policy.front_scan = ObsTerm(
        func=front_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_front"),
                                        "offset": FRONT_SCAN["offset"]},
        noise=Unoise(n_min=-0.01, n_max=0.01))


@configclass
class RspFlatV3VEnvCfg(RspFlatV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_front_scan(self)


@configclass
class RspFlatV3VEnvCfg_PLAY(RspFlatV3EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_front_scan(self)


@configclass
class RspStairsV3VEnvCfg(RspStairsV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_front_scan(self)


@configclass
class RspStairsV3VEnvCfg_PLAY(RspStairsV3EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_front_scan(self)
