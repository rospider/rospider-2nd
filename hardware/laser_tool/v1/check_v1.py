#!/usr/bin/env python3
"""Laser holder v1 (draw_v1.py): does it hide the arm's depth camera, and is it strong enough?

Run (ROS container, repository root):  python3 hardware/laser_tool/v1/check_v1.py
Writes v1_camera.png and v1_checks.json next to this file.

CAMERA. The camera sits on link4 and the gripper on link5, so with joint5 = 0 the tool is always
at the same place in the picture, whatever the arm does. The gripper (vendor meshes) and the
holder's parts are drawn into the 640 x 400 picture of the Aurora 930 (73.8 deg across, as in
sim_weld.py) and rays from the camera are tested against them.
STRENGTH. Hand formulas for beams, with assumed loads and printed-plastic numbers; no FEM, no test.
"""
import contextlib
import io
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
src = (HERE / "draw_v1.py").read_text().split("# ---- the drawing")[0].replace("print(json.dumps(num, indent=1))", "")
g = {"__file__": str(HERE / "draw_v1.py"), "__name__": "draw_v1"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "draw_v1.py", "exec"), g)
for k in ("placed", "mesh_of", "pusher_at", "CHAIN", "PALM", "Q_ON", "Q_OFF", "AXIS_X", "TAIL_Z", "LASER_D", "LASER_L", "BORE",
          "TUBE_WALL", "TUBE_Z", "SERVO", "PIVOT", "tip", "PUSHER", "ROOT", "with_crank"):
    globals()[k] = g[k]
sys.path.insert(0, str(ROOT / "src/rsp_arm"))
from rsp_arm.kinematics import Arm  # noqa: E402
from rsp_arm.weld import view_pose  # noqa: E402

URDF = ROOT / "src/rsp_description/urdf/rospider.urdf"
W, H, HFOV = 640, 400, 1.288
F = W / 2 / math.tan(HFOV / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2
cam, grip = Arm(URDF, tip="depth_cam_frame"), Arm(URDF, tip="gripper_link")


def T(arm, q):
    p, R = arm.fk(q)
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p
    return M


q0 = np.zeros(5)
C_G = np.linalg.inv(T(cam, q0)) @ T(grip, q0)             # gripper_link -> camera (optical, z forward) [m]


def box(x, y, z):
    c = np.array([[x[i], y[j], z[k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return c[np.array(f)]


def cyl(cx, cy, r, z, n=40):
    a = np.linspace(0, 2 * math.pi, n + 1)
    lo = np.stack([cx + r * np.cos(a), cy + r * np.sin(a), np.full(n + 1, z[0])], 1)
    hi = lo.copy(); hi[:, 2] = z[1]
    c0, c1 = np.array([cx, cy, z[0]]), np.array([cx, cy, z[1]])
    t = []
    for i in range(n):
        t += [(lo[i], lo[i + 1], hi[i + 1]), (lo[i], hi[i + 1], hi[i]), (c0, lo[i + 1], lo[i]), (c1, hi[i], hi[i + 1])]
    return np.array(t)


def bar(poly, w=6.0):
    t = []
    for a, b in zip(poly[:-1], poly[1:]):
        lo, hi = np.minimum(a, b) - w / 2, np.maximum(a, b) + w / 2
        t.append(box((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])))
    return np.concatenate(t)


def gripper(q):
    return np.concatenate([PALM] + [placed(ln, q) for ln in CHAIN])


r_out = BORE / 2 + TUBE_WALL
V1 = {
    "pointer": cyl(AXIS_X, 0, LASER_D / 2, (TAIL_Z, TAIL_Z + LASER_L)),
    "tube": cyl(AXIS_X, 0, r_out, TUBE_Z),
    "saddle": np.concatenate([box((SERVO["x"][1], SERVO["x"][1] + 3), (-29.5, 29.5), (22, 50)),
                              box((18, SERVO["x"][1] + 3), (-29.5, -26.5), (22, 50)), box((18, SERVO["x"][1] + 3), (26.5, 29.5), (22, 50)),
                              box((AXIS_X + r_out - 1, SERVO["x"][1] + 3), (-10, 10), (50, 55))]),
}
V0 = {"pointer": cyl(14.0, 0, 6.5, (63.6, 153.6)), "tube": cyl(14.0, 0, 9.4, (62.0, 109.1))}


def to_cam(tris_mm):
    P = tris_mm.reshape(-1, 3) / 1000.0
    return (P @ C_G[:3, :3].T + C_G[:3, 3]).reshape(-1, 3, 3)


def mask_of(tris_mm):
    m = np.zeros((H, W), np.uint8)
    Tc = to_cam(tris_mm)
    Tc = Tc[(Tc[:, :, 2] > 0.005).all(1)]
    uv = np.stack([F * Tc[:, :, 0] / Tc[:, :, 2] + CX, F * Tc[:, :, 1] / Tc[:, :, 2] + CY], -1)
    for t in np.round(uv).astype(np.int32):
        cv2.fillConvexPoly(m, t, 1)
    return m.astype(bool)


def blocked(tris_mm, target_mm):
    """Is the straight line from the camera to the point (gripper_link, mm) cut by any triangle?"""
    Tc = to_cam(tris_mm)
    p = (C_G[:3, :3] @ (np.asarray(target_mm, float) / 1000.0)) + C_G[:3, 3]
    d = p                                                  # the camera is the origin; t = 1 at the target
    e1, e2 = Tc[:, 1] - Tc[:, 0], Tc[:, 2] - Tc[:, 0]
    h = np.cross(d, e2); a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = -Tc[:, 0]
    u = f * (s * h).sum(1)
    qv = np.cross(s, e1); v = f * (qv @ d)
    t = f * (e2 * qv).sum(1)
    return bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 0.999)).any())


def pix(p_mm):
    p = (C_G[:3, :3] @ (np.asarray(p_mm, float) / 1000.0)) + C_G[:3, 3]
    return [round(float(F * p[0] / p[2] + CX), 1), round(float(F * p[1] / p[2] + CY), 1), round(float(p[2]), 3)]


out = {"camera_in_gripper_frame_mm": [round(float(v) * 1000, 1) for v in np.linalg.inv(C_G)[:3, 3]]}
scenes = {}
for name, q in (("on", Q_ON), ("off", Q_OFF), ("open", 0.0)):
    scenes[f"v1_{name}"] = np.concatenate([gripper(q), *V1.values(), bar(pusher_at(q))])
scenes["gripper_only_on"] = gripper(Q_ON)
scenes["v0_on (pads 13 mm apart)"] = np.concatenate([gripper(-0.43), *V0.values()])
masks = {k: mask_of(v) for k, v in scenes.items()}
out["picture_hidden_pct"] = {k: round(float(m.mean() * 100), 1) for k, m in masks.items()}
out["hidden_rows (0 = top, 399 = bottom)"] = {k: [int(np.flatnonzero(m.any(1)).min()), int(np.flatnonzero(m.any(1)).max())] if m.any() else None for k, m in masks.items()}

# the laser spot and the seam around it, while following (gripper at ON)
S = scenes["v1_on"]
exit_z = TAIL_Z + LASER_L
spot = {}
for d in (15, 20, 25, 30, 40, 50, 60, 80):
    p = [AXIS_X, 0, exit_z + d]
    u = pix(p)
    spot[d] = {"pixel": u[:2], "in_picture": bool(0 <= u[0] < W and 0 <= u[1] < H), "seen": not blocked(S, p)}
out["spot_by_distance_ahead_of_the_exit_mm"] = spot
seam = {}
for d in (40, 50, 60):
    seen = [(not blocked(S, [AXIS_X, y, exit_z + d])) and 0 <= pix([AXIS_X, y, exit_z + d])[0] < W and 0 <= pix([AXIS_X, y, exit_z + d])[1] < H
            for y in np.arange(-60, 60.1, 2.0)]
    seam[d] = round(float(np.mean(seen) * 100), 0)
out["seam_within_60mm_each_side_of_the_spot_seen_pct"] = seam

# the look before the pass: the arm at the view pose, the seam 0.36 m ahead and 0.05 m below base_link, 0.15 m long
view = view_pose(cam, np.array([0.36, 0.0, -0.05]))
if view is not None:
    q = np.concatenate([view[0], [0.0]])
    B_C = T(cam, q)
    for name in ("v1_on", "v1_off", "v1_open", "gripper_only_on"):
        m = masks[name]; seen = []; rows = []
        for y in np.arange(-0.075, 0.0751, 0.0025):
            p = np.linalg.inv(B_C) @ np.array([0.36, y, -0.05, 1.0])
            u, v = F * p[0] / p[2] + CX, F * p[1] / p[2] + CY
            inside = 0 <= u < W and 0 <= v < H
            seen.append(bool(inside and not m[int(round(v)), int(round(u))])); rows.append(v)
        out.setdefault("look_pose_seam_seen_pct", {})[name] = round(float(np.mean(seen) * 100), 0)
    out["look_pose_seam_rows"] = [round(float(min(rows))), round(float(max(rows)))]
    out["look_pose_camera_to_seam_m"] = round(float(view[2]), 3)

# picture
img = np.full((H, W, 3), 245, np.uint8)
img[masks["v1_open"] & ~masks["v1_on"]] = (225, 205, 180)
img[masks["v1_on"]] = (60, 130, 235)
img[masks["gripper_only_on"]] = (150, 150, 150)
u = pix([AXIS_X, 0, exit_z + 50])
cv2.circle(img, (int(u[0]), int(u[1])), 5, (40, 170, 40), -1)
for y in np.arange(-60, 60.1, 4.0):
    w_ = pix([AXIS_X, y, exit_z + 50])
    cv2.circle(img, (int(w_[0]), int(w_[1])), 1, (40, 170, 40), -1)
cv2.putText(img, "grey: gripper at ON   orange: holder v1 at ON   light blue: fingers and pusher with the gripper open",
            (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 1, cv2.LINE_AA)
cv2.putText(img, "green: laser spot 50 mm ahead of the exit, and the seam 60 mm to each side", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 1, cv2.LINE_AA)
cv2.imwrite(str(HERE / "v1_camera.png"), cv2.resize(img, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST))

# ---- strength (hand formulas)
E_PLA, S_ALONG, S_ACROSS = 2500.0, 45.0, 25.0   # MPa: printed PLA/PETG stiffness, strength along the layers, between the layers
F_BTN, T_STALL = 5.0, 1180.0                    # N assumed for the button (tact switches: 1.5-3 N); N mm, the URDF's effort limit of r_joint
arm_r = float(np.hypot(*(tip - PIVOT)[1:]))     # screw tip to the crank's axis
F_STALL = T_STALL / arm_r
post_h = float(PUSHER[1][0] - PUSHER[0][0])     # the post, from the crank's top face to the arm
st = {"loads": {"button_N (assumed)": F_BTN, "servo_stall_at_the_screw_N": round(F_STALL, 1), "screw_radius_mm": round(arm_r, 1)}}


def beam(Fn, L, b, h):
    """Cantilever, force at the end: stress at the root [MPa], deflection at the end [mm]. h is in the force's direction."""
    I = b * h ** 3 / 12
    return Fn * L / (b * h * h / 6), Fn * L ** 3 / (3 * E_PLA * I)


for label, (b, h) in (("post 6x6", (6.0, 6.0)), ("post 6x10 (10 in the push direction)", (6.0, 10.0))):
    r = {}
    for ln, Fn in (("button", F_BTN), ("stall", F_STALL)):
        s, d = beam(Fn, post_h, b, h)
        r[ln] = {"stress_MPa": round(s, 1), "deflection_mm": round(d, 3), "safety_along_layers": round(S_ALONG / s, 1), "safety_between_layers": round(S_ACROSS / s, 1)}
    st[label] = r
st["post_height_mm"] = round(post_h, 1)
# the bracket's neck between the saddle and the tube: pointer hanging 47 mm ahead of it, and the screw's side push 12 mm ahead
M_PTR = 0.045                                   # kg assumed: pointer with batteries + tube
lever = (TAIL_Z + LASER_L / 2) - 52.0
for label, (wy, tz) in (("neck 8x4 (first sketch)", (8.0, 4.0)), ("neck 20x5 (drawn now)", (20.0, 5.0))):
    r = {}
    for ln, acc in (("1 g", 1.0), ("5 g knock", 5.0)):
        M = M_PTR * 9.81 * acc * lever
        r[ln] = {"stress_MPa": round(M / (wy * tz * tz / 6), 1)}
    for ln, Fn in (("button", F_BTN), ("stall", F_STALL)):
        Tq = Fn * (float(tip[2]) - 52.0)                         # twisting the neck about x
        a, b_ = max(wy, tz), min(wy, tz)
        k = 1 / 3 * (1 - 0.63 * b_ / a)                          # thin-rectangle torsion constants
        tau = Tq / (k * a * b_ * b_); tw = Tq * 5.0 / (E_PLA / 2.7 * k * a * b_ ** 3)
        r[ln] = {"shear_MPa": round(tau, 1), "twist_deg": round(math.degrees(tw), 2), "spot_shift_mm": round(tw * (TAIL_Z + LASER_L + 50 - 52.0), 2)}
    st[label] = r
st["assumed"] = {"E_MPa": E_PLA, "strength_along_layers_MPa": S_ALONG, "strength_between_layers_MPa": S_ACROSS, "pointer_and_tube_kg": M_PTR}
out["strength"] = st
(HERE / "v1_checks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
