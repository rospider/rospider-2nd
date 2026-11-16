#!/usr/bin/env python3
"""Stand test for rospider_walk.usd: hold the official stance on flat ground, no policy.

  ./rospider rl rl/scripts/stance_test.py [--secs 4] [--z0 0.10]

Each actuator setting (kp, kd, armature) gets its own robot, dropped from --z0 (base_link
origin) in the stance from config/hardware.yaml. Reports per setting after --secs:
  base_z       base_link origin height above ground [mm] (final, and min over the run)
  base_feet    base_link origin minus mean foot centre height [mm] (what the
               rospider-rl height terms measure)
  bottom       lowest point of the base_link collision shapes above ground [mm]
  tilt         max body tilt [deg]
  sat          fraction of joint-steps with |torque| at the 2.45 N.m limit (last 2 s)
  tau_max      max |torque| over the last 2 s [N.m]
  drift        horizontal base drift [mm]
"""
import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--secs", type=float, default=4.0)
parser.add_argument("--z0", type=float, default=0.10)
parser.add_argument("--fixed", type=int, default=0)
parser.add_argument("--nograv", type=int, default=0)
parser.add_argument("--selfcol", type=int, default=1)
parser.add_argument("--settings", default="100:2:0.01,100:2:0.03,150:4:0.03,80:2:0.01,60:1.5:0.01")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import torch  # noqa: E402
import yaml  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
USD = REPO / "data/usd" / (os.environ.get("RSP_ST_USD") or "rospider_walk.usd")
EFFORT, VEL = float(os.environ.get("RSP_ST_EFFORT", 2.45)), 5.82

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=1000.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=1000.0))

settings = [tuple(float(v) for v in s.split(":")) for s in args.settings.split(",")]
robots = []
for i, (kp, kd, arm) in enumerate(settings):
    cfg = ArticulationCfg(
        prim_path=f"/World/robot_{i}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(USD), activate_contact_sensors=False,
            joint_drive_props=(sim_utils.JointDrivePropertiesCfg(drive_type=os.environ["RSP_ST_DRIVE"]) if os.environ.get("RSP_ST_DRIVE") else None),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0, disable_gravity=bool(args.nograv)),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=bool(args.fixed),
                enabled_self_collisions=bool(args.selfcol), solver_position_iteration_count=16,
                solver_velocity_iteration_count=2)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(i * 0.8, 0.0, args.z0), joint_pos=dict(HW["stance"])),
        soft_joint_pos_limit_factor=0.95,
        actuators={"legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_joint"], effort_limit_sim=EFFORT, velocity_limit_sim=VEL,
            stiffness=kp, damping=kd, armature=arm)},
    )
    robots.append(Articulation(cfg))
sim.reset()

dt = sim.get_physics_dt()
steps = int(args.secs / dt)
stats = []
for r in robots:
    r.write_joint_state_to_sim(r.data.default_joint_pos, torch.zeros_like(r.data.default_joint_pos))
    r.set_joint_position_target(r.data.default_joint_pos)
    stats.append({"zmin": 9.0, "tilt": 0.0, "sat": 0, "n": 0, "tau": 0.0})
feet = robots[0].find_bodies("end_.*")[0]
base = robots[0].find_bodies("base_link")[0][0]
p0 = [r.data.root_pos_w[0, :2].clone() for r in robots]
for k in range(steps):
    for r in robots:
        r.set_joint_position_target(r.data.default_joint_pos)
        r.write_data_to_sim()
    sim.step()
    for r, s in zip(robots, stats):
        r.update(dt)
        z = r.data.root_pos_w[0, 2].item()
        s["zmin"] = min(s["zmin"], z) if k * dt > 0.3 else s["zmin"]
        g = r.data.projected_gravity_b[0]
        s["tilt"] = max(s["tilt"], torch.rad2deg(torch.arccos((-g[2]).clamp(-1, 1))).item())
        if k * dt > args.secs - 2.0:
            tau = r.data.applied_torque[0].abs()
            s["sat"] += int((tau > EFFORT * 0.98).sum())
            s["n"] += tau.numel()
            s["tau"] = max(s["tau"], tau.max().item())

lines = []
for (kp, kd, arm), r, s, q0 in zip(settings, robots, stats, p0):
    z = r.data.root_pos_w[0, 2].item()
    fz = r.data.body_pos_w[0, feet, 2].mean().item()
    drift = (r.data.root_pos_w[0, :2] - q0).norm().item()
    jerr = (r.data.joint_pos[0] - r.data.default_joint_pos[0]).abs().max().item()
    lines.append(
        f"kp={kp:g} kd={kd:g} arm={arm:g}: base_z {z*1000:.1f} (min {s['zmin']*1000:.1f}) "
        f"base_feet {(z - fz)*1000:.1f} foot_z {fz*1000:.1f} tilt {s['tilt']:.1f} "
        f"sat {s['sat']/max(s['n'],1):.3f} tau_max {s['tau']:.2f} drift {drift*1000:.1f} jerr {jerr:.3f}")
r = robots[-1]
names = r.joint_names
for j, n in enumerate(names):
    lines.append(f"  {n:16s} tau {r.data.applied_torque[0, j].item():+.2f} err {(r.data.joint_pos[0, j] - r.data.default_joint_pos[0, j]).item():+.3f}")
pv = r.root_physx_view
m = pv.get_masses()[0]; c = pv.get_coms()[0]; inv = pv.get_inertias()[0]
for b, n in enumerate(r.body_names):
    if "LF" in n or n == "base_link":
        lines.append(f"  body {n:14s} m {m[b].item()*1000:7.1f} g com {[round(v*1000,1) for v in c[b,:3].tolist()]} I {[f'{v:.1e}' for v in inv[b, [0,4,8]].tolist()]}")
try:
    gc = pv.get_gravity_compensation_forces()[0]
    lines.append("  gravcomp " + " ".join(f"{n.split('_')[0][:2]}{n.split('_')[1]} {gc[6 + j].item() if gc.numel() > 18 else gc[j].item():+.2f}" for j, n in enumerate(r.joint_names)))
    lines.append(f"  gravcomp size {gc.numel()} dof order {r.joint_names}")
except Exception as e:
    lines.append(f"  gravcomp failed {e!r}")
lim = r.data.joint_pos_limits[0]
for j, n in enumerate(r.joint_names):
    if "LF" in n:
        lines.append(f"  lim {n} {lim[j].tolist()} stiff {r.data.joint_stiffness[0,j].item():.0f} arm {r.data.joint_armature[0,j].item():.3f} fric {r.data.joint_friction_coeff[0,j].item():.3f}")
out = REPO / "data/outputs/stance_test.txt"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
os._exit(0)
