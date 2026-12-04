#!/usr/bin/env python3
"""A look at rsp_rl.tasks.weld_fx without the robot (site-plan.md S6): a workpiece, a tool moved
along the seam with the arc on for a few seconds, the bead cooling; pictures at a few moments.

  ./rospider rl rl/scripts/weld_fx_check.py   -> data/outputs/site/weld_fx_check.png
"""
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, enable_cameras=True).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "rl/source/rsp_rl"))
from rsp_rl.tasks.weld_fx import WeldFx  # noqa: E402

import os  # noqa: E402
import traceback  # noqa: E402


def _die(*exc):                                   # an Isaac app does not end on an exception: end it here
    traceback.print_exception(*exc)
    os._exit(1)


sys.excepthook = _die
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=400.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=400.0))
L, Z = 0.15, 0.05
for name, size, pos in (("plate", (0.12, L, 0.006), (-0.06 + 0.006, 0.0, Z - 0.003)), ("wall", (0.006, L, 0.06), (0.003, 0.0, Z + 0.03))):
    c = sim_utils.CuboidCfg(size=size, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.33, 0.34, 0.36), metallic=0.7, roughness=0.5))
    c.func(f"/World/{name}", c, translation=pos)
cam = Camera(CameraCfg(prim_path="/World/cam", update_period=0.0, height=400, width=640, data_types=["rgb"],
                       spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=2 * 10.0 * math.tan(0.6)),
                       offset=CameraCfg.OffsetCfg(pos=(-0.35, 0.25, 0.30), rot=(1.0, 0.0, 0.0, 0.0), convention="world")))
sim.reset()
print("CHECK reset", flush=True)
cam.set_world_poses_from_view(eyes=__import__("torch").tensor([[-0.30, 0.22, 0.26]], device="cuda:0"),
                              targets=__import__("torch").tensor([[0.0, 0.0, Z]], device="cuda:0"))
fx = WeldFx(np.array([0.0, L / 2, Z]), np.array([0.0, -L / 2, Z]), np.array([-1.0, 0.0, 1.0]), tool=(0.0, 0.0, 0.046))
# link5's z axis along the bisector into the corner, the tip 3 mm out of it
zaxis = np.array([1.0, 0.0, -1.0]) / math.sqrt(2)
yaxis = np.array([0.0, 1.0, 0.0])
xaxis = np.cross(yaxis, zaxis)
R = np.stack([xaxis, yaxis, zaxis], 1)
w = math.sqrt(1 + np.trace(R)) / 2
q = (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))
dt, shots, t = 0.055, [], 0.0
for k in range(int(22 / dt)):
    t = (k + 1) * dt
    s = min(1.0, t / 15.0)
    arc = t < 15.0
    tip = np.array([0.0, L / 2 - s * L, Z]) - zaxis * 0.003 + np.array([0.0, 0.0, 0.0])
    p5 = tip - zaxis * (0.08 + 0.046)
    fx.update(t, dt, p5, q, arc)
    if k % 4 == 0:
        fx.cool(t)
    if k % 40 == 0:
        print(f"CHECK t {t:.1f} beads {len(fx.beads)}", flush=True)
    sim.step(render=False)
    if any(abs(t - ts) < dt / 2 for ts in (4.0, 10.0, 16.0, 21.5)):
        for _ in range(4):
            sim.render()
        cam.update(dt, force_recompute=True)
        img = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)[..., ::-1].copy()
        cv2.putText(img, f"t {t:.1f} s arc {'on' if arc else 'off'}", (10, 30), 0, 0.8, (0, 255, 255), 2)
        shots.append(img)
print("WELD_FX_CHECK", fx.summary(), flush=True)
out = REPO / "data/outputs/site/weld_fx_check.png"
cv2.imwrite(str(out), np.vstack([np.hstack(shots[:2]), np.hstack(shots[2:4])]))
print("WROTE", out, flush=True)
import os  # noqa: E402
os._exit(0)
