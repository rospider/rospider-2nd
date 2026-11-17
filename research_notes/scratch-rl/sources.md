# From-scratch RL for ROSpider: source notes (2026-11-16)

Purpose: a sourced reference for a pure from-scratch walking task (no joint-space gait prior) for ROSpider
(18 bus servos, 3.3 kg, body about 0.085 m above the floor, 0.08-0.22 m/s, 18 Hz policy, servo max about 5.8 rad/s,
Isaac Lab 2.3.1 manager-based, rsl_rl 3.0.1 PPO, 2048 envs).

What was already tried in this repo (read in source: `rl/source/rsp_rl/rsp_rl/tasks/walk_v2.py`, `walk_v3.py`,
`docs/design/stairs-training.md` sections 5, 7, 12):
- v1: incremental action + about 30 reward terms from rospider-rl. Policies found still postures (kneeling with feet
  up, still tripod) and never passed the first riser.
- v2: absolute joint targets (stance + 0.5 a) and the Isaac Lab Spot flat reward set, rescaled (std 0.1 m/s for
  linear tracking, Spot `TripodGaitReward` weight 10, Spot `joint_position_penalty` -0.7, Spot
  `action_smoothness_penalty` -1.0). Learned to stand / stopped at the riser.
- v3 (current): tripod gait prior + 0.5 rad residual, phase sin/cos in the observation.

Marking used below:
- **[read]** = I opened the file or paper text myself on 2026-11-16 and copied the value.
- **[read 11-15]** = opened by the earlier session (`research_notes/hexapod-rl-sensor-fusion/rl_repos_rewards.md`),
  not re-opened today.
- **[secondary]** = from an abstract, search summary, or memory; not verified.
- **[inference]** = my own reasoning or arithmetic, not from a source.

Source snapshots used:
- Isaac Lab: the installed copy in the training container, `/opt/rospider/IsaacLab` (VERSION file `2.3.1`, git commit
  `5c2ec81cb17532d32f7922dd7fcaae40d123b71a`). Public tree:
  https://github.com/isaac-sim/IsaacLab/tree/v2.3.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity
- rsl_rl: installed `rsl-rl-lib 3.0.1` in the same container.
- legged_gym: https://github.com/leggedrobotics/legged_gym, master at commit `8fa29acc6fd1910c3d9659eef6310bdd301cde0a`
  (2025-05-29), raw files downloaded.
- Walk These Ways: https://github.com/Improbable-AI/walk-these-ways, master at commit
  `0e7236bdc81ce855cbe3d70345a7899452bdeb1c` (2024-06-16), raw files downloaded.
- Hexapod repositories: local snapshots in the session scratchpad (fetched 2026-11-15).

---

## 1. legged_gym / Rudin et al. 2022, "Learning to Walk in Minutes Using Massively Parallel Deep RL"

Paper: https://arxiv.org/abs/2109.11978 (CoRL 2021, PMLR 164, 2022). Code: https://github.com/leggedrobotics/legged_gym

### 1.1 Reward table in the paper (Table 2, appendix A.3) [read]

phi(x) := exp(-||x||^2 / 0.25). Weights are multiplied by dt.

| Term | Definition | Weight |
| --- | --- | --- |
| Linear velocity tracking | phi(v*_b,xy - v_b,xy) | 1 dt |
| Angular velocity tracking | phi(w*_b,z - w_b,z) | 0.5 dt |
| Linear velocity penalty | -v_b,z^2 | 4 dt |
| Angular velocity penalty | -||w_b,xy||^2 | 0.05 dt |
| Joint motion | -||q_ddot||^2 - ||q_dot||^2 | 0.001 dt |
| Joint torques | -||tau||^2 | 0.00002 dt |
| Action rate | -||q*_dot||^2 | 0.25 dt |
| Collisions | -n_collision | 0.001 dt |
| Feet air time | sum_f (t_air,f - 0.5) | 2 dt |

### 1.2 Reward weights in the code (they differ from the paper) [read]

`legged_gym/envs/base/legged_robot_config.py`, `class rewards.scales` (ANYmal-C rough inherits these unchanged):

```
termination = -0.0
tracking_lin_vel = 1.0
tracking_ang_vel = 0.5
lin_vel_z = -2.0
ang_vel_xy = -0.05
orientation = -0.
torques = -0.00001
dof_vel = -0.
dof_acc = -2.5e-7
base_height = -0.
feet_air_time =  1.0
collision = -1.
feet_stumble = -0.0
action_rate = -0.01
stand_still = -0.
only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)
tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
```

ANYmal-C rough (`anymal_c/mixed_terrains/anymal_c_rough_config.py`): `base_height_target = 0.5`, `max_contact_force = 500.`,
`only_positive_rewards = True`, scales unchanged; `penalize_contacts_on = ["SHANK", "THIGH"]`,
`terminate_after_contacts_on = ["base"]`; PD `stiffness 80, damping 2`, `action_scale = 0.5`, `decimation = 4`
(sim dt 0.005 -> 50 Hz policy); actuator network for ANYdrive. [read]

ANYmal-C flat (`anymal_c/flat/anymal_c_flat_config.py`): `orientation = -5.0`, `torques = -0.000025`,
`feet_air_time = 2.`, `heading_command = False`, `resampling_time = 4.`, `ang_vel_yaw = [-1.5, 1.5]`,
friction `[0., 1.5]`; PPO actor/critic `[128, 64, 32]`, `entropy_coef = 0.01`, `max_iterations = 300`. [read]

A1 (`a1/a1_config.py`): `stiffness 20, damping 0.5`, `action_scale = 0.25`, `torques = -0.0002`,
`dof_pos_limits = -10.0`, `soft_dof_pos_limit = 0.9`. [read]

All scales are multiplied by dt in `_prepare_reward_function` ("remove zero scales + multiply non-zero ones by dt"). [read]

### 1.3 Formulas (legged_robot.py) [read]

```python
def _reward_feet_air_time(self):
    contact = self.contact_forces[:, self.feet_indices, 2] > 1.
    contact_filt = torch.logical_or(contact, self.last_contacts)
    self.last_contacts = contact
    first_contact = (self.feet_air_time > 0.) * contact_filt
    self.feet_air_time += self.dt
    rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
    rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
    self.feet_air_time *= ~contact_filt
    return rew_airTime
```
- Paid once per touchdown; a step shorter than 0.5 s is a negative contribution. Gated off when ||cmd_xy|| <= 0.1.
- `_reward_tracking_lin_vel` = exp(-sum((cmd_xy - v_xy)^2) / tracking_sigma).
- `_reward_stand_still` = sum|q - q_default| * (||cmd_xy|| < 0.1) (penalises motion at zero command; weight 0 by default).
- `_reward_collision` = number of penalised bodies with contact force norm > 0.1.
- `_reward_termination` = reset_buf * ~time_out_buf (weight 0 by default).
- `compute_reward`: after summing, `if only_positive_rewards: rew_buf = clip(rew_buf, min=0)`; the termination term is
  added after the clipping.

### 1.4 Commands [read]

Base config: `lin_vel_x = [-1.0, 1.0]`, `lin_vel_y = [-1.0, 1.0]`, `ang_vel_yaw = [-1, 1]`, `heading = [-3.14, 3.14]`,
`heading_command = True`, `resampling_time = 10.`, `curriculum = False`, `max_curriculum = 1.`.
`_resample_commands` ends with `self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2)`
("set small commands to zero"). Paper: commands are "kept constant for the duration of an episode" in the curriculum
description.

Command curriculum (`update_command_curriculum`, off by default): if mean episode tracking_lin_vel reward >
0.8 x its max, widen `lin_vel_x` by 0.5 on both sides up to `max_curriculum`. [read]

### 1.5 Terrain curriculum [read]

Code (`_update_terrain_curriculum`):
```python
distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
move_up = distance > self.terrain.env_length / 2
move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
# Robots that solve the last level are sent to a random one
```
Terrain: 8 m x 8 m tiles, 10 rows (levels) x 20 cols, `max_init_terrain_level = 5`, proportions
`[smooth slope, rough slope, stairs up, stairs down, discrete] = [0.1, 0.1, 0.35, 0.25, 0.2]`.
Paper: stairs and obstacles from 5 cm to 20 cm step height, slopes 0 to 25 deg; level up when the robot walks past the
border of its tile, down when it moved less than half the distance its command required; robots solving the top level go
to a random level "to increase the diversity and avoid catastrophic forgetting".

### 1.6 Terminations, episode, PPO [read]

- `check_termination`: reset if any `terminate_after_contacts_on` body has contact force > 1 N, or time out.
  Episode `episode_length_s = 20`. Time-outs are bootstrapped ("send_timeouts"); the paper (sec. 2.2.2, Fig. 10) shows
  bootstrapping lowers critic loss and raises total reward.
- PPO (`LeggedRobotCfgPPO`): `init_noise_std = 1.0`, `[512, 256, 128]` ELU, `value_loss_coef = 1.0`,
  `use_clipped_value_loss = True`, `clip_param = 0.2`, `entropy_coef = 0.01`, `num_learning_epochs = 5`,
  `num_mini_batches = 4`, `learning_rate = 1.e-3`, `schedule = 'adaptive'`, `gamma = 0.99`, `lam = 0.95`,
  `desired_kl = 0.01`, `max_grad_norm = 1.`, `num_steps_per_env = 24`, `max_iterations = 1500`.
- Paper Table 3: batch 98304 (4096x24), mini-batch 24576, 5 epochs, clip 0.2, entropy 0.01, gamma 0.99, GAE 0.95,
  desired KL 0.01, adaptive lr (kl > 2 kl* -> lr = max(1e-5, lr/1.5); kl < 0.5 kl* -> lr = min(1e-2, 1.5 lr)).
- Paper on nsteps: 24 steps at 50 Hz = 0.5 s; too few steps per robot hurt learning (Fig. 4).

### 1.7 Statements relevant to a hexapod [read]

- "the policy is free to adopt any gait ... it always converges to a trotting gait, but there are often artifacts in
  the behavior, such as a dragging leg or unreasonably high or low base heights. After tuning of the reward weights..."
- Cassie: "We find that an additional reward encouraging standing on a single foot is necessary to achieve a walking
  gait." [inference: this is the closest published analogue of the hexapod problem; a statically stable or
  double-support stance is a local optimum unless a term pays for single-support / swing.]
- "neither the reward function nor the action space has any gait-dependent elements."

---

## 2. Isaac Lab 2.3.1 velocity locomotion task

Files (installed copy, commit 5c2ec81): `isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`,
`.../mdp/rewards.py`, `.../mdp/curriculums.py`, `.../config/{anymal_c,anymal_d,go1,go2,spot}/...`.

### 2.1 Base `LocomotionVelocityRoughEnvCfg` [read]

Rewards (`RewardsCfg`):
```
track_lin_vel_xy_exp  weight=1.0   std=sqrt(0.25)
track_ang_vel_z_exp   weight=0.5   std=sqrt(0.25)
lin_vel_z_l2          weight=-2.0
ang_vel_xy_l2         weight=-0.05
dof_torques_l2        weight=-1.0e-5
dof_acc_l2            weight=-2.5e-7
action_rate_l2        weight=-0.01
feet_air_time         weight=0.125  sensor .*FOOT, threshold=0.5
undesired_contacts    weight=-1.0   .*THIGH, threshold=1.0
flat_orientation_l2   weight=0.0
dof_pos_limits        weight=0.0
```
- `track_lin_vel_xy_exp` = exp(-sum((cmd_xy - v_b,xy)^2) / std^2) (`isaaclab/envs/mdp/rewards.py`).
- `action_rate_l2` = sum((a_t - a_{t-1})^2) (squared sum).
- `feet_air_time` (velocity mdp) = sum((last_air_time - threshold) * first_contact) * (||cmd_xy|| > 0.1).
  Same as legged_gym.
- `undesired_contacts` = number of bodies whose max force over the history > threshold.
- RewardManager multiplies every term by `weight * dt` (reward_manager.py line 149).
- Also available in the velocity mdp: `feet_air_time_positive_biped` (min mode time with single stance, clamped at
  threshold), `feet_slide` (foot xy speed x contact), `stand_still_joint_deviation_l1` (joint deviation when
  ||cmd_xy|| < 0.06).

Commands: `resampling_time_range=(10.0, 10.0)`, `rel_standing_envs=0.02`, `rel_heading_envs=1.0`,
`heading_command=True`, `heading_control_stiffness=0.5`, ranges `lin_vel_x=(-1.0, 1.0)`, `lin_vel_y=(-1.0, 1.0)`,
`ang_vel_z=(-1.0, 1.0)`, `heading=(-pi, pi)`. `UniformVelocityCommand` does NOT zero small commands (only standing envs
get exactly 0), unlike legged_gym.
Actions: `JointPositionActionCfg(scale=0.5, use_default_offset=True)`.
Terminations: `time_out`; `base_contact = illegal_contact(body "base", threshold 1.0)`.
Curriculum: `terrain_levels_vel`: `move_up = distance > terrain_generator.size[0] / 2`;
`move_down = distance < ||cmd_xy|| * max_episode_length_s * 0.5`, not when moving up.
Terrain: `ROUGH_TERRAINS_CFG`, size (8.0, 8.0), 10 rows x 20 cols, `max_init_terrain_level=5`, pyramid stairs and
inverted stairs 0.2 each with `step_height_range=(0.05, 0.23)`, step width 0.3; boxes 0.2 (0.05-0.2 m); random rough
0.2 (0.02-0.10 m); slopes 0.1 + 0.1 (0-0.4).
Sim: `decimation = 4`, `sim.dt = 0.005` (50 Hz policy), `episode_length_s = 20.0`, contact sensor every physics step.
Events: friction 0.8/0.6 fixed, base mass +-5 kg, base CoM +-5 cm, reset base velocity +-0.5, joints reset by scale
0.5-1.5, push +-0.5 m/s every 10-15 s.

### 2.2 Robot configs [read]

| Config | Changes from base |
| --- | --- |
| ANYmal-C rough | robot only |
| ANYmal-C flat | `flat_orientation_l2 = -5.0`, `dof_torques_l2 = -2.5e-5`, `feet_air_time = 0.5`, plane, no height scan, no terrain curriculum |
| ANYmal-D rough / flat | identical to ANYmal-C |
| Go1 / Go2 rough | `actions.joint_pos.scale = 0.25`; `feet_air_time = 0.01` (.*_foot); `undesired_contacts = None`; `dof_torques_l2 = -0.0002`; `track_lin_vel_xy_exp = 1.5`; `track_ang_vel_z_exp = 0.75`; `dof_acc_l2 = -2.5e-7`; no push; base mass (-1, 3) kg; joints reset (1.0, 1.0); reset velocities 0; no CoM randomisation; boxes 0.025-0.1 m; rough noise 0.01-0.06 |
| Go1 / Go2 flat | + `flat_orientation_l2 = -2.5`, `feet_air_time = 0.25` |

PPO (`anymal_c/agents/rsl_rl_ppo_cfg.py`): `num_steps_per_env = 24`, `max_iterations = 1500`, `init_noise_std=1.0`,
`[512, 256, 128]` ELU, `value_loss_coef=1.0`, `clip_param=0.2`, `entropy_coef=0.005`, 5 epochs, 4 mini-batches,
`learning_rate=1.0e-3`, adaptive, `gamma=0.99`, `lam=0.95`, `desired_kl=0.01`, `max_grad_norm=1.0`; flat: 300 iterations,
`[128, 128, 128]`. `AnymalC...WithSymmetryCfg` adds `RslRlSymmetryCfg(use_data_augmentation=True,
data_augmentation_func=anymal.compute_symmetric_states)`. Go2 PPO: same but `entropy_coef=0.01`.

### 2.3 Spot flat (how it differs) [read]

`config/spot/flat_env_cfg.py` and `config/spot/mdp/rewards.py`.
- Actions `scale=0.2`. Commands `resampling_time_range=(10.0, 10.0)`, `rel_standing_envs=0.1`, no heading,
  `lin_vel_x=(-2.0, 3.0)`, `lin_vel_y=(-1.5, 1.5)`, `ang_vel_z=(-2.0, 2.0)`. Policy obs include base lin vel.
- Sim `decimation = 10`, `sim.dt = 0.002` (50 Hz), episode 20 s, cobblestone terrain, no height scan.
- Terminations: time out; `body_contact` on `["body", ".*leg"]` > 1 N; `terrain_out_of_bounds`.
- Rewards:

| Term | Weight | Params | Formula (rewards.py) |
| --- | --- | --- | --- |
| air_time | 5.0 | mode_time 0.3, velocity_threshold 0.5 | if cmd>0 or v>thr: per foot t_min=min(max(t_air,t_contact),mode) if max < mode else 0; else clip(t_contact - t_air, +-mode) |
| base_angular_velocity | 5.0 | std 2.0 | exp(-abs(w_cmd - w_z) / std) |
| base_linear_velocity | 5.0 | std 1.0, ramp_rate 0.5, ramp_at_vel 1.0 | exp(-||v_cmd - v_xy|| / std) * max(1, 1 + 0.5(||v_cmd|| - 1)) |
| foot_clearance | 0.5 | std 0.05, tanh_mult 2.0, target 0.1 | exp(-sum((z_foot - 0.1)^2 * tanh(2 ||v_foot,xy||)) / std) |
| gait | 10.0 | std 0.1, max_err 0.2, velocity_threshold 0.5, pairs (fl,hr),(fr,hl) | product of exp(-(se_air+se_contact)/std) sync terms and 4 async terms |
| action_smoothness | -1.0 | | ||a_t - a_{t-1}|| (L2 norm, not squared) |
| air_time_variance | -1.0 | | var(clip(last_air, max 0.5)) + var(clip(last_contact, max 0.5)) |
| base_motion | -2.0 | | 0.8 v_z^2 + 0.2 (|w_x| + |w_y|) |
| base_orientation | -3.0 | | ||g_xy|| |
| foot_slip | -0.5 | threshold 1.0 | sum contact * ||v_foot,xy|| |
| joint_acc | -1.0e-4 | joints .*_h[xy] | ||q_ddot|| (norm) |
| joint_pos | -0.7 | stand_still_scale 5.0, velocity_threshold 0.5 | ||q - q_default||, x5 when no command and slow |
| joint_torques | -5.0e-4 | | ||tau|| (norm) |
| joint_vel | -1.0e-2 | joints .*_h[xy] | ||q_dot|| (norm) |

- PPO (`spot/agents/rsl_rl_ppo_cfg.py`): `max_iterations = 20000`, `value_loss_coef=0.5`, `entropy_coef=0.0025`,
  otherwise as ANYmal.
- Differences from the base set: abs-exponential (L1) tracking kernels with weight 5; explicit gait (pair sync) term;
  air-time with a mode time (pays alternation, not long swings); clearance only while the foot moves; penalties use
  norms instead of squared sums; leg contact terminates; 20000 iterations instead of 1500.

### 2.4 Notes for the hexapod from the Isaac Lab source [inference unless marked]

- `feet_air_time` is gated on ||cmd_xy|| > 0.1 m/s [read]. With ROSpider commands of 0.08-0.22 m/s, a large share of
  commands, and every pure-yaw command, get no air-time reward at all. The threshold must be rewritten for this robot.
- `threshold = 0.5` s in `feet_air_time` is the swing time of a 1 Hz tripod [inference]. Any shorter swing scores
  negative. The hexapod value must sit below the intended swing time (Z.O.E. uses 0.15 s, ShauryaSen 0.2 s, see 4.x).
- `std = 0.5` m/s in `track_lin_vel_xy_exp`: for a 0.15 m/s command, standing earns exp(-0.0225/0.25) = 0.91 of the
  maximum [inference arithmetic]. The kernel must be rescaled to the command range (see 5.1).
- `terrain_levels_vel` needs distance > size/2 = 4 m on 8 m tiles [read]; at 0.15 m/s x 20 s the robot covers 3 m, so it
  can never level up on default tiles [inference arithmetic]. The repo already uses 4 m tiles and a 2.9 m rule.
- The Spot `action_smoothness_penalty` is a norm with weight -1. With `init_noise_std=1.0` and 18 actions,
  E||a_t - a_{t-1}|| is about sqrt(2*18) = 6, i.e. about -6 per second at the start against a maximum task reward of
  10 per second [inference arithmetic]. v2 used this term at -1; the repo logs show the noise std collapsing to
  0.04-0.06 (stairs-training.md 12.2, 12.5). A plausible contributor to v2 standing [inference, not tested].
- The Spot `joint_position_penalty` (-0.7, x5 when standing) pulls toward the default pose while walking too
  [read formula]; v3 turned it off because it fought the prior (stairs-training.md 12).

---

## 3. Gait-conditioned (phase clock) rewards

### 3.1 Walk These Ways (Margolis & Agrawal, CoRL 2022)

Paper: https://arxiv.org/abs/2212.03238. Code: https://github.com/Improbable-AI/walk-these-ways
(`go1_gym/envs/rewards/corl_rewards.py`, `go1_gym/envs/base/legged_robot.py`, `scripts/train.py`).

Desired contact state (`_step_contact_targets`) [read]:
- `gait_indices = (gait_indices + dt * f) mod 1`; per-foot index = gait_indices + offsets (phase, offset, bound) from the
  gait command; stance occupies index < duration (0.5), warped so stance maps to [0, 0.5) and swing to [0.5, 1).
- Smoothed desired contact C_i = Phi(x)(1 - Phi(x - 0.5)) + Phi(x - 1)(1 - Phi(x - 1.5)) with Phi the Normal CDF with
  std `kappa_gait_probs = 0.07` (x = foot index mod 1). C = 1 in stance, 0 in swing, smooth at transitions.
- Clock observation: `clock_inputs[:, i] = sin(2 pi foot_index_i)` (4 values).

Reward functions [read, copied]:
```python
def _reward_tracking_contacts_shaped_force(self):
    foot_forces = torch.norm(self.env.contact_forces[:, self.env.feet_indices, :], dim=-1)
    desired_contact = self.env.desired_contact_states
    reward = 0
    for i in range(4):
        reward += - (1 - desired_contact[:, i]) * (
                    1 - torch.exp(-1 * foot_forces[:, i] ** 2 / self.env.cfg.rewards.gait_force_sigma))
    return reward / 4

def _reward_tracking_contacts_shaped_vel(self):
    foot_velocities = torch.norm(self.env.foot_velocities, dim=2).view(self.env.num_envs, -1)
    desired_contact = self.env.desired_contact_states
    reward = 0
    for i in range(4):
        reward += - (desired_contact[:, i] * (
                    1 - torch.exp(-1 * foot_velocities[:, i] ** 2 / self.env.cfg.rewards.gait_vel_sigma)))
    return reward / 4

def _reward_feet_clearance_cmd_linear(self):
    phases = 1 - torch.abs(1.0 - torch.clip((self.env.foot_indices * 2.0) - 1.0, 0.0, 1.0) * 2.0)
    foot_height = (self.env.foot_positions[:, :, 2]).view(self.env.num_envs, -1)
    target_height = self.env.commands[:, 9].unsqueeze(1) * phases + 0.02 # offset for foot radius 2cm
    rew_foot_clearance = torch.square(target_height - foot_height) * (1 - self.env.desired_contact_states)
    return torch.sum(rew_foot_clearance, dim=1)
```
`_reward_raibert_heuristic`: squared xy error between the foot position in the yaw frame and nominal stance +
phase * v_cmd * (0.5 / f) (yaw term: y offset = phase * w_cmd * stance_length/2 * 0.5/f, sign flipped on rear feet).
`_reward_action_smoothness_1` = sum((q_target,t - q_target,t-1)^2); `_2` = sum((q_t - 2 q_{t-1} + q_{t-2})^2) on joint
targets. `_reward_feet_slip` = sum(contact * ||v_foot,xy||^2).

Weights in `scripts/train.py` [read]:
```
Cfg.reward_scales.tracking_contacts_shaped_force = 4.0
Cfg.reward_scales.tracking_contacts_shaped_vel = 4.0
Cfg.rewards.gait_force_sigma = 100.
Cfg.rewards.gait_vel_sigma = 10.
Cfg.rewards.kappa_gait_probs = 0.07
Cfg.reward_scales.raibert_heuristic = -10.0
Cfg.reward_scales.feet_clearance_cmd_linear = -30.0
Cfg.reward_scales.orientation_control = -5.0
Cfg.reward_scales.feet_slip = -0.04
Cfg.reward_scales.action_smoothness_1 = -0.1
Cfg.reward_scales.action_smoothness_2 = -0.1
Cfg.reward_scales.dof_vel = -1e-4
Cfg.reward_scales.jump = 10.0
Cfg.reward_scales.lin_vel_z = -0.02
Cfg.reward_scales.ang_vel_xy = -0.001
Cfg.reward_scales.collision = -5.0
Cfg.reward_scales.feet_air_time = 0.0
Cfg.rewards.only_positive_rewards = False
Cfg.rewards.only_positive_rewards_ji22_style = True
Cfg.rewards.sigma_rew_neg = 0.02
```
Defaults (`legged_robot_config.py`): `tracking_lin_vel = 1.0`, `tracking_ang_vel = 0.5`, `tracking_sigma = 0.25`,
`tracking_sigma_yaw = 0.25`, `torques = -0.00001` (Go1 config `-0.0001`), `dof_acc = -2.5e-7`, `action_rate = -0.01`.
Go1: `stiffness 20`, `damping 0.5`, `action_scale = 0.25`, `hip_scale_reduction = 0.5`, `decimation = 4` (50 Hz).
Paper Table 1 lists the same terms with weights x dt (0.02): tracking 0.02 / 0.01, contact force -0.08, contact vel -0.08,
footswing height -0.6, Raibert -0.2, etc. [read]

Reward combination (legged_robot.py `compute_reward`) [read]:
```python
elif self.cfg.rewards.only_positive_rewards_ji22_style:
    self.rew_buf[:] = self.rew_buf_pos[:] * torch.exp(self.rew_buf_neg[:] / self.cfg.rewards.sigma_rew_neg)
```
Paper: "we force the total reward to be a positive linear function of the task reward by computing it as
r_task exp(c_aux r_aux) ... (we use c_aux = 0.02). This way, the agent is always rewarded for progress towards the task,
more when auxiliary objectives are satisfied and less when they are not." Concern stated: "the robot might abandon its
task or choose an early termination when the task reward is overwhelmed by penalties". [read]

Commands (train.py) [read]: `lin_vel_x [-1.0, 1.0]`, `lin_vel_y [-0.6, 0.6]`, `ang_vel_yaw [-1.0, 1.0]`,
`gait_frequency_cmd_range [2.0, 4.0]`, `gait_duration_cmd_range [0.5, 0.5]`, `footswing_height_range [0.03, 0.35]`,
`resampling_time = 10`, grid adaptive curriculum thresholds `tracking_lin_vel 0.8`, `tracking_ang_vel 0.7`,
`tracking_contacts_shaped_vel/force 0.90`, `binary_phases = True`, `gaitwise_curricula = True`.
Terminations: base contact; `use_terminal_body_height = True` with `terminal_body_height = 0.05`;
`use_terminal_roll_pitch = True`, `terminal_body_ori = 1.6`. Episode 20 s.
Domain randomisation: `lag_timesteps = 6` randomised (physics steps of 0.005 s, i.e. up to 30 ms), friction 0.1-3.0,
restitution 0-0.4, added mass -1..3 kg, gravity offset +-1 m/s^2, motor strength 0.9-1.1, motor offset +-0.02 rad,
no pushes. History 30 observations, two previous actions observed.
PPO (`go1_gym_learn/ppo_cse`): same as legged_gym (entropy 0.01, lr 1e-3 adaptive, gamma 0.99, lam 0.95, clip 0.2,
5 epochs, 4 mini-batches, 24 steps, init noise std 1.0, [512, 256, 128]). [read]

Note for ROSpider [inference]: WTW runs 2-4 Hz gaits at 50 Hz, i.e. 6-12 policy ticks per half cycle. A 1.0 Hz tripod at
18 Hz is 9 ticks per half cycle, the same range, so the clock rewards are not obviously too fast for 18 Hz.

### 3.2 Rapid Locomotion (Margolis et al., RSS 2022), on standing / jittering

Paper: https://arxiv.org/abs/2205.02824 [read]. Fig. 3 caption: "No Curriculum fails to learn meaningful velocity
control; its heatmaps correspond to a robot jittering in place". Text: "the robot's random exploration at the start of
training rarely results in fast body motion. Hence, the reward almost always remains small, providing minimal learning
signal." Fixed by the box / grid adaptive velocity curriculum.

### 3.3 Siekmann et al. 2021, "Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition"

Paper: https://arxiv.org/abs/2011.01387 (ICRA 2021) [read].
- E[R(s, phi)] = sum_i c_i E[I_i(phi)] q_i(s) + beta; phase indicators from Von Mises distributed interval start/end
  (shared kappa); swing: penalise foot force; stance: penalise foot speed.
- E[R_bipedal] = E[C_frc(phi + theta_left)] q_left_frc + E[C_frc(phi + theta_right)] q_right_frc
  + E[C_spd(phi + theta_left)] q_left_spd + E[C_spd(phi + theta_right)] q_right_spd.
- Clock inputs p = sin(2 pi (phi + theta_left) / L), sin(2 pi (phi + theta_right) / L) plus phase ratios r in the state.
- Multi-gait reward: 0.400 E[R_bipedal] + 0.300 E[R_cmd] + 0.100 E[R_smooth] + 0.100 (omega - 1) q_standing_cost
  + 0.100 (-1) q_hop_sym + 1.
- Measures (Table II): q_frc = 1 - exp(-omega ||foot_frc||^2 / 100); q_spd = 1 - exp(-2 omega ||foot_spd||^2);
  q_xdot = 1 - exp(-2 omega |xdot_des - xdot|); q_ydot same; q_orientation = 1 - exp(-3 (1 - (q_act^T q_des)^2));
  q_action_diff = 1 - exp(-5 ||a_t - a_{t-1}||); q_torque = 1 - exp(-0.05 ||tau||);
  q_pelvis_acc = 1 - exp(-0.10 (||pelvis_rot|| + ||pelvis_acc||)).
- omega = (1 + exp(-50 (r_swing - 0.15)))^-1 switches the speed and phase terms off in the standing region;
  standing cost q_standing = 1 - exp(-(err_sym + 20 q_action_diff)).
- Policy 40 Hz, PD 2000 Hz, LSTM 2x128, output 10 joint targets + 10 PD gain sets; fixed exploration std e^-1;
  mirror loss; PPO lr 1e-4, 4 epochs, batch 32 trajectories up to 300 steps; 150 M samples; dynamics randomisation
  includes "the execution rate of the policy", joint damping x[0.3, 4.0], mass x[0.5, 1.5], friction [0.35, 1.1],
  encoder offset +-0.05 rad.
- Kernel choice: "1 - exp(-|x|) ... a desire to have a reward bounded by 0 and 1."

### 3.4 CPG-RL (Bellegarda & Ijspeert, RA-L 2022), action-space prior, quadruped

Paper: https://arxiv.org/abs/2211.00458 [read via arXiv HTML summary]. Unitree A1; policy 100 Hz, CPG and PD 1 kHz
(Kp 100, Kd 2); action [mu, omega, psi] per leg, mu in [1, 2], omega in [0, 4.5] Hz, psi in [-1.5, 1.5]; CPG states
always observed. Reward with f(x) = exp(-||x||^2/0.25): vx and vy tracking 0.75 dt each, yaw 0.5 dt, -v_z^2 2 dt,
-||w_xy||^2 0.05 dt, work -|tau (q_dot_t - q_dot_{t-1})| 0.001 dt. Commands +-1 m/s, resampled every 5 s, episode 20 s,
reset on base or thigh contact. PPO as legged_gym. This is a gait structure in the action space, not "from scratch" in
the joint space; included because it is the canonical CPG-RL baseline.

---

## 4. Hexapod-specific from-scratch RL

### 4.1 Hiwonder SpiderPi, Berkeley (Kawawa-Beaudan 2022; Zang & Zakhor IROS 2023; Zang et al. 2024) - positive result

Same vendor as ROSpider, 18 LX-224HV serial bus servos, no real-time joint feedback on the robot.
- Kawawa-Beaudan, "Learning to Walk: Legged Hexapod Locomotion from Simulation to the Real World", UCB/EECS-2022-146:
  https://www2.eecs.berkeley.edu/Pubs/TechRpts/2022/EECS-2022-146.html [read, full text]
- Zang & Zakhor, "Perceptive Hexapod Legged Locomotion for Climbing Joist Environments", UCB/EECS-2023-89 / IROS 2023:
  https://www2.eecs.berkeley.edu/Pubs/TechRpts/2023/EECS-2023-89.html [read, full text]
- Zang et al., "Versatile Locomotion Skills for Hexapod Robots", https://arxiv.org/abs/2412.10628 [read, PDF text]

Setup [read]: Isaac Gym, legged_gym PPO, policy 25 Hz (dt 0.005 x 8) and "4 physics engine substeps" ("its low inertial
links require small time steps in simulation"); 4000 envs, 8000 iterations x 24 steps, 4 mini-batches of 24000;
actor/critic MLP [128, 64, 32] ELU (2023: 1-layer LSTM 64 encoder); friction 0.5-1.25; pushes every 8 s.
Action: direct joint targets; "For the method without prior we adopt the action scale 4" (actions clipped to
+-s*a_max then divided by s, a_max about 2.094 rad). Observations: base roll/pitch/yaw, joint positions, previous actions
(+ heights). Teacher with joint angles, student without (joint angles were "critical for performance").

Reward (Kawawa-Beaudan 2022, Table 3.2) [read]:
| Term | Expression | Weight |
| --- | --- | --- |
| Linear velocity in body x | clip(v_x, -0.4, 0.4) | 1e3 |
| Linear velocity in body y | v_y^2 | -1e2 |
| Angular velocity yaw | w_z^2 | -1e0 |
| Ground impact | ||f_t - f_{t-1}||^2 | -1e-1 |
| Collision | 1{coxa, femur, or base contacting terrain} | -1e0 |
| Action rate | ||a_t - a_{t-1}||^2 | 5 x -1e-1 |
| Action magnitude | ||a_t||^2 | -1e-1 |
| Torques | ||tau||^2 | 1e-2 x -1e-1 |
| Joint acceleration | ((q_dot_t - q_dot_{t-1})/dt)^2 | -1e-5 |
| Joint limit | clip(q_min - q, max 0) + clip(q - q_max, min 0) | -1e0 |

Zang & Zakhor 2023 (Table 2.2) [read]: global x velocity clip(v_x, -0.4, 0.4) 1e2; body y velocity v_y^2 -1e1;
global heading theta^2 -3e1; yaw rate -1e0; ground impact -1e-1; collision 1{coxa, femur, base} -1e0; action rate -5e-1;
action magnitude -1e-2; torques -1e-3; joint acceleration -1e-5; joint limit (q in [-1, 1] rad) -1e0;
end-effector height ||z_ee|| -1e1. Versatile 2024 (Table I): same top terms; stairs column: forward 1e2,
v_y^2 -1e1, action rate -5e-1, joint acc -1e-5, joint limit -1e0, global y deviation ||y - y_start||^2 -1e2 (others 0).
Rough-terrain runs terminate "if the robot's yaw exceeds pi/3 to incentivize agents to scale obstacles rather than
turning away from them" (2022).

Results [read]:
- 2022: "even without periodic motion priors, our prior-free methods learn that optimal movement is periodic"; the flat
  prior-free policy "learns a gait that resembles a wave gait". The with-prior policy on flat ground "learns a rapid
  foot-tapping behavior ... shuffle forward"; the with-prior rough policy "frequently gets stuck on the leading edge of a
  joist". Hardware joists in 15 s: prior-free rough 3, with-prior rough almost 1, flat policies stuck.
- 2022: contacts on base, coxa and femur are penalised because this "discourages it from learning degenerate policies
  lying motionless on the terrain to avoid incurring negative rewards."
- 2024 stairs: riser curriculum 4.5 cm -> 18 cm, tread 30 -> 18 cm; hardware stairs climbed 6.0/7, 7.0/7, 7.6/8 steps up.
  No gait prior: "we train our controllers without human-defined prior gait knowledge."
- Caveat [inference]: these are single-direction (forward) tasks with a dominant linear progress reward, not velocity
  tracking; the reward has no positive term other than forward speed, so standing scores about 0 and anything that moves
  forward scores more.

### 4.2 sim-daas/hexasim (PhantomX Mark IV, 18 AX-12A) - from scratch with an annealed clock, plus a negative-results log

Repo: https://github.com/sim-daas/hexasim [read: README, `research/hexapod-RL-tuning-guide.md`,
`source/hexasim/hexasim/tasks/manager_based/hexasim/hexapod_env_cfg.py`, `mdp/rewards.py`, `hexapod_env.py`].
README: "learns to walk and climb from scratch in Isaac Lab with PPO. There is no scripted gait, and the gait clock is
annealed out during training." Isaac Lab 3.0, 50 Hz (dt 1/200, decimation 4), 4096 envs, about 6.5 h per 4000 iterations.

Negative results log (tuning guide) [read], each a hexapod trap:
- Phase 1: alive +1 with weak height penalty -> "dropped to the ground and dragged itself".
- Phase 4 "Stand Still" exploit: "take 2-3 steps, achieve a stable stance, and freeze ... Standing still safely farms
  the +1.0 alive bonus". Fix: stand_still penalty clamp(0.1 - v_x, 0) weight -10 so standing nets 0.
- Phase 5 "Sliding" exploit: belly sliding earned forward velocity with frozen joints (zero action-rate and torque cost).
- Phase 7: bent-knee local optimum (femur on the ground), persisted for thousands of iterations; "Simply training
  longer does not help"; fix: direct penalty on the exploited state (femur height < 0.05 m, -30) and higher base floor.
- Phase 9: "Hanging Toe": a position-only clearance reward clamp(foot_z, 0, 0.02) paid a leg held permanently in the air.
  World-frame velocity terms to stop yaw drift: "a failure ... robot adopted a severely broken gait using only 2 or 3
  legs, perpetually rotating".
- Phase 10: MSE on contact forces -> "Floor is Lava" (legs kept airborne); "never square raw simulator signals with
  unbounded transients (contact forces, torques, impulses)". PhysX spikes of 28-49 N on a 1.2 kg robot.
- Phase 10c: Gaussian swing-height kernel evaluated over the whole cycle paid planted feet 0.83 of the maximum ->
  dragging; fix: swing-only and normalised by the number of swinging legs.
- Phase 11: duty factor 5/6 with tripod offsets {0, pi} commanded 6-leg support 2/3 of the cycle -> dragging; fixed to
  duty 0.5.
- Phase 16: "2 airborne, 4 dragging" from the per-leg reward economy; Phase 16b femur-tracking was satisfied by
  compensating with the tibia while the foot stayed down; Phase 17: L1 swing-height error in metres too small
  (-1.6 total), fixed by normalising by step height.
- Phase 18: remaining dragging legs explained by "The true fear is Episode Termination" -> "dragging must become
  mathematically worse than dying".

Final S0a/S0b design (`hexapod_env_cfg.py`) [read]:
- Per-leg clock sin/cos (12) in the observation; tripod offsets {0, pi}, duty 0.5; clock frequency
  `clamp(cmd_x / 0.20, min=0.8, max=2.5)` Hz; standing envs freeze the clock and drop clock terms.
- Clock reward (S0a): `cpg_z_target_kernel_reward`: mean over swinging legs of exp(-(e/sigma)^2), e = toe height -
  (half-sine target of 0.038 m above an adaptive contact baseline); sigma 0.01; weight 5.0. Stance legs earn nothing.
- `cpg_force_target_penalty` (L1 error of the normal force vs a stance half-sine peaking at weight/3);
  `cpg_coxa_contact_reward`; `cpg_stance_rigidity_penalty` (femur/tibia speed in stance); weights ramped by
  `LinearAnnealRewardWeight` (e.g. cpg_z 0 -> -10 over steps 1500-45000 in the base config).
- Economy (S0a): `alive = 10.0`; `stand_still = -75.0` ("stand_still at v = 0 costs 1.5 x alive, so standing ... stays
  below a falling-prone gait ... and above falling: walking > standing > falling"); `base_height` -60 below 0.13 m;
  `non_foot_body` -30; `terminating` -5.
- S0b tracking: `track_lin_vel_xy` = exp(-|e|^2/sigma^2) - l1_scale |e|_1, sigma 0.05, l1_scale 1.0, weight 30.0
  ("the policy was nearly command-insensitive at x10"); `track_ang_vel_z` sigma 0.1 rad/s, weight 10.0.
- S0b phase-free floors: `swing_clearance` weight 5.0 (per foot, peak clearance over an airborne interval scored once at
  touchdown as min(peak/0.03, 1); standing scores 0); `stance_rigidity_contact` -0.5 (toe tangential speed + 0.1 sum|q_dot|
  on legs in contact); standing-mode terms `standing_contact` +5, `standing_joint_speed` -0.2, `standing_pose` -3,
  `standing_load_share` -5 (sum|F_n - W/6|/W); `swing_radial` -2; `touchdown_reach` -600; `leg_proximity` -400;
  `action_beyond_clip` -10; `forward_velocity`, `stand_still`, `base_height`, `foot_clearance` removed.
- Commands (S0b): resampled every 5 s; 10 % standing; 15 % turn on the spot (|yaw| 0.1-0.4); 30 % walk with
  v_y +-0.05 and yaw +-0.4; 55 % straight; `lin_vel_x=(0.05, 0.20)`.
- Terminations: time out; root height above terrain < 0.05 m. Terrain curriculum `terrain_levels_cmd`.
- Later stages anneal the clock and clock rewards out "over the first 30 % of the run"; stairs: `climb_progress` +40
  and `path_progress` +200, both pay only a new best (zero while stalled).
- Servo model (`actuators/ax12a.py`): `q_goal = delay(quantise(q_cmd))`, latency 1-2 physics steps (5-10 ms), stall
  torque x0.9-1.1, compliance slopes {16, 32, 64}, backlash 0.3-1.0 deg, Coulomb 0-0.05; read dropouts modelled.
- Results (README): "pi_S0 trained from scratch; every gate passes with 0 falls in 17,408 episodes"; blind stairs
  11.3 cm pass 0.52, 13.3 cm (about the static reach limit) 0.20. Real robot (earlier session [read 11-15]): flat
  walking at a 0.05 m/s command only, 2026-11-13.

### 4.3 Z.O.E. hexapod (Waveshare ST3215 bus servos, 5 kg) - from scratch, omnidirectional, simulation only

Repo: https://github.com/Rithwik-Ravi/Z.O.E.-Hexapod-Isaac-Lab-Reinforced-Learning [read: `params.py`,
`mdp/rewards.py`, README]. Isaac Sim 4.5 / Isaac Lab manager-based, 50 Hz, no prior.
- Action q_default + 0.50 a, slew clamp 6 deg per step (5.236 rad/s), random delay 0-2 policy steps.
- Commands: vx -0.25..0.30, vy +-0.20, wz +-0.60, 10 % standing, 30 % yaw-dominant envs (|wz| 0.30-0.60, |v| < 0.05),
  resampled every 3-5 s.
- Weights (`ZoeRewardParams`): `track_lin_vel_xy_exp 2.0` with std 0.13 ("so standing still earns <= 25% reward at
  0.15 m/s cmd"), `track_ang_vel_z_exp 1.0` std 0.25, `termination_penalty -200.0`, `dof_torques_l2 -5e-3`,
  `action_rate_l2 -0.05`, `dof_acc_l2 -1e-7`, `dof_pos_limits -1.0`, `feet_air_time 0.25` threshold 0.15 s,
  `fewer_than_3_feet_contact -0.5` ((3 - n)^2), `fewer_than_4_feet_contact -0.05`, `undesired_contacts -1.0`,
  `base_height_l2 -50.0`, `flat_orientation_l2 -0.5` flat / 0 terrain, `lin_vel_z_l2 -2.0` flat / -0.5 terrain,
  `foot_tip_slip -0.1`, `foot_tip_clearance 0.1`, `stand_still_posture -0.5`, `stand_still_feet_grounded 1.0`,
  `joint_vel_limit -0.01`, `torque_limit -0.5` above 2.10 N m ("Restored from -1.0 (Probe P4 throttled to 0.094 m/s)").
- All stand/move gates use `is_cmd_stopped`: |cmd_xy| < 0.05 and |cmd_yaw| < 0.05, "ensuring pure-yaw and small diagonal
  commands receive full swing/clearance rewards". Air time uses the same gate (not the 0.1 m/s Isaac Lab gate).
- Evaluation gate includes "leg duty >= 40% & tripod balance <= 15pp". Reported (author, sim): forward 0.15 -> 0.154,
  yaw 0.40 -> 0.417, strafe 0.12 -> 0.108, backward -0.12 -> -0.103 m/s [read 11-15]. Terrain stage "NOT READY".

### 4.4 qorhvma/RLForHexapod - from scratch walking and a privileged stair teacher (sim only)

Repo: https://github.com/qorhvma/RLForHexapod [read: `tasks/walk/config/hexapod/env_cfg.py`,
`deploy/mixed_phase_v1/README.md`]. 50 Hz, joint scale coxa 0.5 / femur 1.0 / tibia 1.0, no prior.
- Walk rewards: alive 0.01, `track_lin_vel_xy_exp` 1 with std 0.1 (comment: "0.2m/s 명령에 서 있으면 0.02, std 0.5였을
  때는 0.85"), `track_ang_vel_z_exp` 0.5 std 0.25, `track_base_height_exp` 1.0 std 0.02, `tibia_vertical` 0.5,
  `feet_air_time_error` -0.05 (target 0.3 s, std 0.1), `lin_vel_z_l2` -2.0, `ang_vel_xy_l2` -0.05,
  `flat_orientation_l2` -1.0, `action_rate_l2` -0.01, `joint_acc_l2` -2.5e-7, `joint_torques_l2` -1e-7.
- Stair teacher: milestone and progress terms (`phase_bonus` 10, `front_fold` 5, `foot_placed` 5, `edge_touch` 2,
  `progress` 30, `backward` -30, `settle_still` 4, termination -500, `flat_orientation_l2` -5, `undesired_contacts` -1,
  `leg_self_contact` -2), reset-state curriculum (start in front of / on the step). Author sim result: top of a 160 mm
  stair 92.7 % for the distilled student, 98.8 % teacher.

### 4.5 ShauryaSen/hexapod-locomotion - negative result with quadruped rewards

Repo: https://github.com/ShauryaSen/hexapod-locomotion [read: README, `hexapod_env_cfg.py`, `hexapod_env.py`].
README: "PPO from scratch learns to stand but not to walk. A six-legged robot is stable standing still, so exploration
never finds a coordinated stride." Rewards in that config: lin_vel 1.0 (exp, sigma = 0.5 x max command), yaw 0.5,
z_vel -2.0, ang_vel -0.05, torque -1.25e-2, accel -2.5e-9, action_rate -0.01, feet_air_time 0.5 (threshold 0.2 s),
undesired_contact -1.0, flat_orientation -5.0, termination -200.0, action_scale 0.35, 50 Hz. Fix used: behaviour
cloning of a scripted tripod (BC + DAgger) then PPO.
[inference] Differences from the working from-scratch cases: no gait/contact-schedule term, termination -200 (makes
any risky exploration expensive), and air time is the only term that pays for lifting a foot.

### 4.6 Other hexapod sources

- "Learning Natural and Robust Hexapod Locomotion over Complex Terrains via Motion Priors" (25.5 kg hexapod, Isaac Gym,
  50 Hz, AMP): https://arxiv.org/abs/2511.03167 [read via arXiv HTML summary]. States "When using rewards from
  quadrupeds, hexapods typically fail to develop the tripod gait." Without the style term: jitter, worse stairs (figures
  only). Real stairs 3-20 cm. Task kernel exp(-||e||/0.15) weight 1, yaw 0.5. No pure-RL run reported.
- "Experience-Learning Inspired Two-Step Reward Method" https://arxiv.org/abs/2401.12389 [read via arXiv HTML summary]:
  hexapod "redundancy ... often lead[s] the robot to neglect two legs"; basic rewards gave "unnatural" gaits "where some
  legs stayed in contact for long periods while others barely touched the ground". Stage I uses WTW-style phase tracking
  (swing force 4, stance velocity 4, Raibert 10, swing height 2) on flat ground; Stage II replaces the gait terms with an
  AMP style reward learned from Stage I rollouts. "Basic + gait rewards: minimal increases in terrain difficulty"
  (i.e. the clock terms held back terrain progress).
- Yang et al. 2023, "Terrain-adaptive CPG with RL for hexapod locomotion", https://arxiv.org/abs/2310.07744
  [secondary: search snippet says feet air time sum(t_air - 0.5), PPO, 4096 envs; CPG action space].
- lrse/hexapod-locomotion-isaac-sim (PhantomX): ANYmal default rewards from scratch, commands +-1.0, DreamWaQ / HIM
  variants, sim only [read 11-15].
- chenpeiting/spider (Hiwonder SpiderPi, LX-224): prior + 0.1 a, 30 Hz, forward only [read 11-15]; not from scratch.
- psu-LiBR/IsaacLab-LiBRHexapod: imitation reward on open-loop gait CSV (3.0, sigma 0.4 rad) for 800 iterations,
  annealed to 0 [read 11-15]; not pure from scratch.
- Not found / not verified: an Isaac Gym "community hexapod env" with published from-scratch results; "DeepGait" is a
  quadruped (ANYmal) gait-planner paper, not a hexapod one [secondary]; Lee et al. 2020 uses a foot trajectory generator
  (prior) [read 11-15].

---

## 5. Remedies for the stand-still local optimum (with source)

| Remedy | What it does | Source |
| --- | --- | --- |
| Tracking kernel width scaled to the command range | Standing must score low: Z.O.E. std 0.13 for <= 25 % at 0.15 m/s; RLForHexapod std 0.1 gives 0.02 at 0.2 m/s; ShauryaSen sigma = 0.5 x max command; hexasim sigma 0.05 | [read] 4.3, 4.4, 4.5, 4.2 |
| L1 term next to the exp kernel | Keeps a slope far from the command where the exp kernel is flat: exp(-e^2/s^2) - |e|_1 | hexasim `track_lin_vel_xy` [read] |
| Abs-exponential kernel | exp(-|e|/std) has slope everywhere | Isaac Lab Spot [read] |
| Linear progress reward | clip(v_x, -0.4, 0.4) x 1e2-1e3, dominant term | Kawawa-Beaudan 2022, Zang 2023/2024 [read] |
| Explicit stand-still penalty when a command is present | clamp(0.1 - v_x, 0) x -10 (cancels alive) ; -75 with alive +10 | hexasim [read] |
| Clip the total at 0 | `only_positive_rewards = True`: avoids early-termination seeking when penalties dominate | legged_gym [read] |
| Multiplicative penalty | r = r_pos exp(r_neg / 0.02): reward always a positive function of task progress | WTW, "ji22 style" [read] |
| Contact schedule from a clock | Penalise force on feet that should swing, foot speed on feet that should stand; standing under a command is then penalised every step | WTW, Siekmann [read]; hexasim (hexapod) [read] |
| Air time with a threshold, paid at touchdown | Short taps score negative; long steps positive; gate on command | legged_gym, Isaac Lab [read] |
| Air time with a mode time | Pays alternation up to 0.3 s, not long holds | Isaac Lab Spot [read] |
| Gate gait terms on "command present", including yaw-only | Z.O.E. `is_cmd_stopped` (|v| < 0.05 and |wz| < 0.05) | [read] |
| Command curriculum | Start narrow, widen when tracking > 80 % (legged_gym), grid adaptive (WTW); without it "jittering in place" | legged_gym, Rapid Locomotion [read] |
| Zero small commands | ||cmd_xy|| < 0.2 -> 0 (on a 1 m/s range) so tiny commands do not create a standing basin | legged_gym [read] |
| Termination choices | legged_gym: termination weight 0, base contact ends the episode, time-outs bootstrapped; WTW: body height < 0.05 m; Z.O.E. and ShauryaSen: -200 (ShauryaSen stood) | [read] |
| Remove the payoff of the exploited state directly | "make the local optimum economically unviable" (femur proximity, base floor) rather than retraining with a new seed | hexasim [read] |
| Contact penalty on base / coxa / femur | prevents "lying motionless on the terrain to avoid incurring negative rewards" | Kawawa-Beaudan 2022 [read] |
| Reward-weight curriculum | Anneal scaffolding terms in/out (`LinearAnnealRewardWeight`); clock rewards in from step 0 failed, delayed until the policy survives the full episode worked better | hexasim [read] |
| Entropy / exploration | entropy 0.01 (legged_gym, Go2, WTW), 0.005 (Isaac Lab ANYmal), 0.0025 (Spot); init noise std 1.0 everywhere; Siekmann fixed std e^-1 | [read] |
| Mirror symmetry | rsl_rl symmetry augmentation (Isaac Lab ANYmal-C cfg), Siekmann mirror loss, hexasim mirror augmentation | [read] |
| gamma for a lower control rate | not in any source; keep the time horizon: gamma = 0.99^(50/18) = 0.9725, lam = 0.95^(50/18) = 0.867 (the repo already uses 0.973 / 0.868) | [inference] |

---

## 6. Low control rate and position-controlled hobby / bus servos

| Item | Value | Source |
| --- | --- | --- |
| 25 Hz policy on LX-224HV bus servos | dt 0.005 x 8 + 4 physics substeps; no joint feedback on hardware -> teacher (with joint angles) / student distillation | Kawawa-Beaudan 2022, Zang 2023 [read] |
| 30 Hz on SpiderPi | PyBullet, trajectory generator + policy | Kawawa-Beaudan 2022 ch. 2 [read] |
| 40 Hz policy, randomised execution rate | Cassie | Siekmann 2021 [read] |
| Action delay randomisation | WTW `lag_timesteps = 6` randomised (physics steps, up to 30 ms); Z.O.E. 0-2 policy steps (0-40 ms); hexasim 1-2 physics steps; ROSpider 0-1 policy step at 18 Hz (stairs-training 12.5) | [read] |
| Slew limit | Z.O.E. 6 deg per step = 5.236 rad/s at 50 Hz; hexasim 3.5 rad/s [read 11-15] | [read] |
| Servo model | hexasim AX-12A: quantisation, delay, compliance slope, backlash 0.3-1.0 deg, stall x0.9-1.1, read dropouts | [read] |
| Action scale | legged_gym/Isaac Lab 0.5 (ANYmal), 0.25 (A1, Go1/Go2), Spot 0.2, Z.O.E. 0.5, ShauryaSen 0.35, RLForHexapod coxa 0.5 / femur 1.0 / tibia 1.0 | [read] |
| PD gains | ANYmal 80 / 2, A1 / Go1 20 / 0.5, Z.O.E. ST3215 Kp 16 Kd 1.6, CPG-RL A1 100 / 2, ROSpider 100 / 2 | [read] |
| Action rate penalty | legged_gym / Isaac Lab -0.01 sum of squares; WTW -0.1 first and second order on joint targets; Z.O.E. -0.05; Zang -0.5; Spot -1.0 on the norm | [read] |
| Torque limit penalty | Z.O.E. -0.5 on (|tau| - 2.10)^2; at -1.0 the robot slowed to 0.094 m/s | [read] |
| Motor offset / strength DR | WTW +-0.02 rad, 0.9-1.1; Siekmann encoder offset +-0.05 rad | [read] |
| 18 Hz tick budget | 1 Hz tripod = 9 ticks per half cycle; servo 5.8 rad/s = 0.32 rad per tick; WTW at 3 Hz/50 Hz = 8 ticks per half cycle | [inference] |
