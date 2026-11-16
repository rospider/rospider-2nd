#!/usr/bin/env python3
"""How much room is under the body? Lowest collision point of each body part, standing.

Question (11/09): can the body clear a 56 mm riser at all? With the official stance the
base_link origin is 68 mm above the feet; the folded arm and sensors hang below it at the
front. This stands the robot on flat ground in the stance and in raised poses (femur and
tibia moved so the feet push down), then reads the world-space bounding box of every
collision prim and prints, per body part: lowest point above the ground, and how far it
reaches ahead of the base origin. A riser of height h can be walked over only by parts
whose lowest point is above h (or that pass above the step while the body is raised).

  RSP_MODEL=rospider_walk ./rospider rl rl/scripts/clearance_probe.py [--raise 0,0.2,0.4]
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--raise", dest="raises", default="0,0.15,0.3,0.45",
                    help="femur and tibia offsets [rad] toward pushing the feet down")
parser.add_argument("--task", default="Rsp-Flat-v2-Play")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=1)
for name in ("push_robot", "actuator_gains", "physics_material", "add_base_mass"):
    if getattr(cfg.events, name, None) is not None:
        setattr(cfg.events, name, None)
cfg.events.reset_base.params["pose_range"] = {}
cfg.events.reset_base.params["velocity_range"] = {}
cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
cfg.terminations.base_too_low = None
cfg.episode_length_s = 1000.0
env = gym.make(args.task, cfg=cfg)
u = env.unwrapped
env.reset()
robot, sim, dt = u.scene["robot"], u.sim, u.physics_dt
J = {n: i for i, n in enumerate(robot.joint_names)}
q0 = robot.data.default_joint_pos.clone()
stage = sim_utils.get_current_stage()
root = "/World/envs/env_0/Robot"
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])

# collision prims, grouped by the robot body they belong to
coll = []
for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
    if prim.HasAPI(UsdPhysics.CollisionAPI):   # meshes, spheres, or an Xform holding them
        rel = str(prim.GetPath())[len(root) + 1:]
        coll.append((rel.split("/")[0], prim))


def run(target, secs):
    for _ in range(int(secs / dt)):
        robot.set_joint_position_target(target)
        u.scene.write_data_to_sim()
        sim.step(render=True)      # render=True keeps the USD xforms in step with physics
        u.scene.update(dt)


print(f"collision prims: {len(coll)} on {len(set(b for b, _ in coll))} bodies", flush=True)
for b, prim in coll[:40]:
    print(f"  coll {b:12s} {prim.GetTypeName():10s} {prim.GetPath()}", flush=True)
for r in (float(v) for v in args.raises.split(",")):
    t = q0.clone()
    for n, i in J.items():
        if n.startswith("femur_"):
            t[:, i] -= r          # femur +: foot up (gait_probe sign test), so - pushes the body up
        elif n.startswith("tibla_"):
            t[:, i] -= r          # tibia +: foot up, so - pushes the body up
    run(t, 2.0)
    cache.Clear()
    base = robot.data.body_pos_w[0, robot.body_names.index("base_link")]
    feet = robot.data.body_pos_w[0, [i for i, n in enumerate(robot.body_names) if n.startswith("end_")]]
    ground = feet[:, 2].min().item() - 0.009     # foot spheres have a 9 mm radius
    # Physics does not write body poses back to USD (fabric), so take each collision prim's box
    # in its body frame from USD (fixed) and place it with the body pose from PhysX.
    from isaaclab.utils.math import quat_apply
    low = {}
    for body, prim in coll:
        bi = robot.body_names.index(body)
        rng = cache.ComputeRelativeBound(prim, stage.GetPrimAtPath(f"{root}/{body}")).ComputeAlignedRange()
        lo, hi = rng.GetMin(), rng.GetMax()
        corners = torch.tensor([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                               device=robot.device, dtype=torch.float)
        q = robot.data.body_quat_w[0, bi].expand(8, 4)
        w = quat_apply(q, corners) + robot.data.body_pos_w[0, bi]
        zmin, xmax = w[:, 2].min().item() - ground, w[:, 0].max().item() - base[0].item()
        if body not in low or zmin < low[body][0]:
            low[body] = (zmin, xmax, str(prim.GetPath())[len(root) + 1:])
    print(f"\nPOSE raise={r:.2f} rad  base origin {(base[2].item() - ground) * 1000:.0f} mm above ground  "
          f"front feet {(feet[:, 0].max() - base[0]).item() * 1000:+.0f} mm ahead of the base", flush=True)
    for body in sorted(low, key=lambda k: low[k][0]):
        if body.startswith(("end_", "tibla_")):
            continue
        z, x, path = low[body]
        print(f"  {body:12s} lowest {z * 1000:6.1f} mm  reaches {x * 1000:+6.0f} mm ahead  ({path})", flush=True)
sys.stdout.flush()
os._exit(0)
