#!/usr/bin/env python3
"""Does the deployment runner (src/rsp_policy_runner core) see what the policy saw in training?

Runs the Play task with one robot and the exported policy. Every step the runner's
ObsBuilder and TripodPrior are fed the simulator's own state (IMU-like angular velocity and
gravity, joint positions and velocities, command), and the result is compared with the
simulator's observation vector and with the joint targets of the action term. Front-scan
terms are taken from the simulator (the depth pipeline is checked separately).

  ./rospider rl rl/scripts/check_runner_parity.py --policy_dir /home/dev/rospider/<export dir> \
      --task Rsp-Stairs-v3 [--steps 300]

Prints the largest difference per observation term and for the targets, then PASS / FAIL.
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy_dir", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--joints", default="measured", choices=["measured", "command"],
                    help="command: the runner uses its own last target as the joint state (joint_source: command on the robot)")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl"),
                str(REPO / "src/rsp_policy_runner")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsp_policy_runner.core import Contract, ObsBuilder, TripodPrior  # noqa: E402

play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=1)
for name in ("push_robot", "actuator_gains"):
    if getattr(cfg.events, name, None) is not None:
        setattr(cfg.events, name, None)
env = gym.make(play, cfg=cfg)
u = env.unwrapped
robot = u.scene["robot"]
act = u.action_manager.get_term("joint_pos")
c = Contract.load(Path(args.policy_dir) / "policy.json")
# The Isaac container has no onnxruntime; the actor is rebuilt from the checkpoint named in
# policy.json (the ONNX graph is checked against it at export time).
sd = torch.load(c.raw["checkpoint"], map_location="cpu", weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
mods = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0])
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    mods += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])
mlp = torch.nn.Sequential(*mods).eval()
mu, sg = sd.get("actor_obs_normalizer._mean"), sd.get("actor_obs_normalizer._std")


def run_policy(x):
    x = torch.tensor(x, dtype=torch.float32)
    if mu is not None:
        x = (x - mu) / (sg + 1e-2)
    return mlp(x).detach().numpy()

jidx = [robot.joint_names.index(n) for n in c.joint_names]
ob = ObsBuilder(c)
pr = TripodPrior(c.joint_names, c.prior)
obs = env.reset()[0]["policy"]
pr.phase = float(act.phase[0])
last = np.zeros(18)
q_cmd, dq_cmd = c.default_pos.copy(), np.zeros(18)
worst = {t["name"]: 0.0 for t in c.terms}
worst_target = 0.0
bounds, o = [], 0
for t in c.terms:
    n = int(np.prod(t["dim"]))
    bounds.append((t["name"], o, o + n))
    o += n

for k in range(args.steps):
    d = robot.data
    vals = {"base_ang_vel": d.root_ang_vel_b[0].cpu().numpy(), "projected_gravity": d.projected_gravity_b[0].cpu().numpy(),
            "velocity_commands": u.command_manager.get_command("base_velocity")[0].cpu().numpy(),
            "joint_pos": (d.joint_pos[0, jidx] - d.default_joint_pos[0, jidx]).cpu().numpy(),
            "joint_vel": d.joint_vel[0, jidx].cpu().numpy(), "actions": last, "gait_phase": pr.phase_obs()}
    if args.joints == "command":                   # as runner_node.py with joint_source: command
        vals["joint_pos"], vals["joint_vel"] = q_cmd - c.default_pos, dq_cmd
    sim = obs[0].cpu().numpy()
    if "front_scan" in worst:
        name, a, b = [x for x in bounds if x[0] == "front_scan"][0]
        vals["front_scan"] = sim[a:b][-c.term_size("front_scan"):]
    mine = ob.build(vals)
    for name, a, b in bounds:
        worst[name] = max(worst[name], float(np.abs(mine[a:b] - sim[a:b]).max()))
    action = run_policy(mine[None, :])[0]          # the runner's observation drives the robot
    prior = pr.step(u.step_dt, vals["velocity_commands"])
    target = c.default_pos + prior + c.scale * action
    obs, _, term, trunc, _ = env.step(torch.tensor(action[None, :], device=u.device))
    obs = obs["policy"]
    # act.sent = the target before the action delay: what the runner sends (walk_v3.py)
    sim_target = getattr(act, "sent", act.processed_actions)[0].cpu().numpy()
    worst_target = max(worst_target, float(np.abs(target - sim_target).max()))   # same joint order (export)
    dq_cmd, q_cmd = (target - q_cmd) / u.step_dt, target.copy()
    last = action.astype(np.float64)
    if bool(term[0] | trunc[0]):
        print(f"episode ended at step {k}; stopping the comparison there")
        break

for name, w in worst.items():
    print(f"  obs {name:18s} max |diff| {w:.2e}")
print(f"  joint targets          max |diff| {worst_target:.2e}")
ok = all(w < 1e-3 for w in worst.values()) and worst_target < 1e-3
print("PASS" if ok else "FAIL")
sys.stdout.flush()
os._exit(0)
