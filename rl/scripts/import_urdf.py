#!/usr/bin/env python3
"""Convert a URDF from src/rsp_description to USD (Isaac Sim 5.1 URDF importer).

  ./rospider rl rl/scripts/import_urdf.py [--urdf rospider_walk] [--out data/usd/<name>.usd]

Settings (same as rospider-rl import_legs_usd.py unless noted):
  merge_fixed_joints  False: the walking model already merged what should be merged;
                      the feet end_* stay separate bodies for contact sensing
  convex_decomp       False: each collision mesh becomes one convex hull
  self_collision      True: legs must not pass through each other
  density 0           masses and inertias come from the URDF
  drive type          force (set after import). The 5.1 importer writes acceleration
                      drives, which scale kp by the joint-space inertia; with them the
                      femurs saturated at 2.45 N.m holding the stance in the air
                      (rl/scripts/stance_test.py, 2026-11-08). Isaac Lab configs in
                      rl/source also set force through joint_drive_props.
Mesh paths (package://) resolve through ROS_PACKAGE_PATH (docker/compose.yaml).
Prints the bodies, joints, total mass and how many collision shapes each body has.
"""
import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--urdf", default="rospider_walk", help="name under src/rsp_description/urdf")
parser.add_argument("--out", default=None)
args = parser.parse_args()
urdf = REPO / "src/rsp_description/urdf" / f"{args.urdf}.urdf"
out = Path(args.out) if args.out else REPO / "data/usd" / f"{args.urdf}.usd"
if not urdf.exists():
    raise SystemExit(f"URDF not found: {urdf}")
out.parent.mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.kit.commands  # noqa: E402
from isaacsim.asset.importer.urdf import _urdf  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

cfg = _urdf.ImportConfig()
cfg.merge_fixed_joints = False
cfg.convex_decomp = False
cfg.fix_base = False
cfg.import_inertia_tensor = True
cfg.self_collision = True
cfg.distance_scale = 1.0
cfg.density = 0.0
cfg.make_default_prim = True
cfg.create_physics_scene = False
cfg.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
cfg.default_drive_strength = 20.0          # Isaac Lab actuator config overrides these
cfg.default_position_drive_damping = 1.0

status, prim = omni.kit.commands.execute(
    "URDFParseAndImportFile", urdf_path=str(urdf), import_config=cfg, dest_path=str(out))
stage = Usd.Stage.Open(str(out))
n_drive = 0
for p in stage.Traverse():
    if p.HasAPI(UsdPhysics.DriveAPI, "angular"):
        UsdPhysics.DriveAPI(p, "angular").GetTypeAttr().Set("force")
        n_drive += 1
# Links without <inertial> (frames: base_footprint, lidar_frame, depth_cam_frame, end_effector_link)
# come out as rigid bodies without a mass, and PhysX then gives each 1 kg: two of them sit at the
# end of the arm, and joint3 could not hold it up (rl/scripts/sim_weld.py, 2026-11-30).
import xml.etree.ElementTree as ET  # noqa: E402

from pxr import Gf  # noqa: E402

massless = {l.get("name") for l in ET.parse(str(urdf)).getroot().findall("link") if l.find("inertial") is None}
n_massless = 0
for p in stage.Traverse():
    if p.GetName() in massless and p.HasAPI(UsdPhysics.RigidBodyAPI):
        m = UsdPhysics.MassAPI.Apply(p)
        m.CreateMassAttr(1e-4)
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-9, 1e-9, 1e-9))
        n_massless += 1
stage.Save()
bodies, cols, mass = [], {}, 0.0
for p in stage.Traverse(Usd.TraverseInstanceProxies()):
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        bodies.append(p.GetName())
        if p.HasAPI(UsdPhysics.MassAPI):
            mass += UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0
    if p.HasAPI(UsdPhysics.CollisionAPI):
        body = str(p.GetPath()).split("/")[2]
        cols[body] = cols.get(body, 0) + 1
rev = sum(1 for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint))
root = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
with open(str(out) + ".txt", "w") as f:
    f.write(f"urdf {urdf.relative_to(REPO)} -> {out}\nstatus {status}\n"
            f"bodies {len(bodies)}, revolute {rev}, mass {mass:.4f} kg, root {root}\n"
            f"collision shapes per body {cols}\nangular drives set to force: {n_drive}\n"
            f"frames without inertia set to 0.1 g: {n_massless} {sorted(massless)}\n")
print(open(str(out) + ".txt").read(), flush=True)
os._exit(0)
