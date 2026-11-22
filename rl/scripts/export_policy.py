#!/usr/bin/env python3
"""Export a trained v3 / v3V policy for the real robot: ONNX actor + a JSON contract.

The JSON holds everything the deployment node must reproduce exactly as in training:
joint order, stance (default joint positions), action scale, the tripod prior constants,
observation terms in order with their sizes, scales, clip and history length, and the
front height-map grid. The node (src/rsp_policy) reads only these two files.

  ./rospider rl rl/scripts/export_policy.py --ckpt <container path> --task Rsp-Stairs-v3 \
      --out /home/dev/rospider/data/outputs/<name>/policy

Writes policy.onnx (input "obs" [1, N] float32, output "actions" [1, 18]; the observation
normaliser is inside the graph) and policy.json, then checks ONNX against torch on random
observations.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=1)
env = gym.make(play, cfg=cfg)
u = env.unwrapped
robot = u.scene["robot"]
act = u.action_manager.get_term("joint_pos")
om = u.observation_manager

# ---- actor ----------------------------------------------------------------------------------
sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
layers = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0])
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    layers += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])


class Norm(torch.nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / (self.std + 1e-2)    # rsl-rl 3 EmpiricalNormalization


if "actor_obs_normalizer._mean" in sd:
    layers.insert(0, Norm(sd["actor_obs_normalizer._mean"].reshape(1, -1), sd["actor_obs_normalizer._std"].reshape(1, -1)))
policy = torch.nn.Sequential(*layers).eval()
n_obs = layers[1].in_features if isinstance(layers[0], Norm) else layers[0].in_features

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
dummy = torch.zeros(1, n_obs)
torch.onnx.export(policy, dummy, str(out / "policy.onnx"), input_names=["obs"], output_names=["actions"],
                  opset_version=17, dynamic_axes=None)

# ---- contract -------------------------------------------------------------------------------
group = om._group_obs_term_names["policy"]
cfgs = om._group_obs_term_cfgs["policy"]
dims = om._group_obs_term_dim["policy"]
terms = []
for name, tc, d in zip(group, cfgs, dims):
    terms.append({
        "name": name, "dim": list(d), "scale": tc.scale if not isinstance(tc.scale, torch.Tensor) else tc.scale.tolist(),
        "clip": list(tc.clip) if tc.clip is not None else None,
        "history_length": tc.history_length, "func": getattr(tc.func, "__name__", str(tc.func)),
        "noise_in_training": repr(tc.noise) if tc.noise is not None else None})
gcfg = cfg.observations.policy
contract = {
    "checkpoint": args.ckpt, "task": args.task, "obs_dim": n_obs, "action_dim": 18,
    "policy_rate_hz": 1.0 / u.step_dt, "physics_dt": u.physics_dt,
    "joint_names": list(act._joint_names),
    "default_joint_pos": {n: float(robot.data.default_joint_pos[0, robot.joint_names.index(n)]) for n in act._joint_names},
    "action": {"type": type(act).__name__, "scale": float(act.cfg.scale),
               "target": "default_joint_pos + prior(phase, command) + scale * actions (actions not clipped)"},
    "prior": {k: getattr(act.cfg, k) for k in ("freq_hz", "lift_femur", "lift_tibia", "swing_per_mps", "swing_max",
                                                 "turn_half_width", "move_threshold", "lat_gain", "lat_max", "lat_coef")
              if hasattr(act.cfg, k)},
    "observation": {
        "order": "history-major per term (Isaac Lab flatten_history_dim): for each term in order, "
                 "its last history_length values oldest first, then the next term",
        "history_length": gcfg.history_length, "terms": terms,
        "joint_pos": "joint position - default_joint_pos, in joint_names order",
        "joint_vel": "joint velocity [rad/s] x 0.05",
        "base_ang_vel": "IMU angular velocity in the base frame [rad/s]",
        "projected_gravity": "gravity unit vector in the base frame (0, 0, -1 when level)",
        "velocity_commands": "[vx m/s, vy m/s, wz rad/s] in the base frame",
        "actions": "last raw policy output (before scale)",
        "gait_phase": "[sin(phase), cos(phase)]; phase advances 2 pi freq_hz dt only while a motion is commanded",
    },
    "actuator": {"kp": 100.0, "kd": 2.0, "effort_limit": 2.45, "velocity_limit": 5.82,
                 "note": "simulated implicit PD; real HX-35H bus servos take position targets",
                 "training": {k: os.environ.get(k, "") for k in (
                     "RSP_SERVO_VEL", "RSP_ACT_DELAY", "RSP_SERVO_RAMP", "RSP_OBS_CMD", "RSP_DECIMATION")}},
}
if "front_scan" in group:
    from rsp_rl.tasks.walk_v3 import FRONT_SCAN
    contract["front_scan"] = {
        **FRONT_SCAN, "frame": "base_link, yaw-aligned (roll / pitch ignored), x forward, y left",
        "grid": "Isaac Lab GridPattern: x from x0 - size_x/2 to x0 + size_x/2 and y likewise, "
                "ordering as patterns.grid_pattern (y outer, x inner) - see rl/scripts/export_policy.py",
        "value": "base_link height - terrain height - offset [m], clipped to +-0.3"}
    sc = u.scene.sensors["height_scanner_front"]
    contract["front_scan"]["ray_starts_base_xy"] = sc.ray_starts[0, :, :2].cpu().tolist()
(out / "policy.json").write_text(json.dumps(contract, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

# ---- check -------------------------------------------------------------------------------------
try:
    import onnxruntime as ort
    s = ort.InferenceSession(str(out / "policy.onnx"))
    x = torch.randn(64, n_obs)
    err = max(abs(s.run(None, {"obs": x[i:i + 1].numpy()})[0] - policy(x[i:i + 1]).detach().numpy()).max() for i in range(64))
    print(f"onnx check: max abs diff {err:.2e} over 64 random observations")
except ImportError:
    print("onnxruntime not installed here; checked shapes only")
print(f"exported {n_obs} -> 18 to {out}")
sys.stdout.flush()
os._exit(0)
