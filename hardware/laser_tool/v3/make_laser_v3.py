#!/usr/bin/env python3
"""Laser end effector v3: the simple one. The pointer sits on the tool axis in a ring holder;
the gripper's servo (ID 24) does one thing only: it presses the pointer's button.

  v3_holder.stl    saddle on the servo's case + one spine + two rings (rear, middle). The gaps
                   are the keep-out places of POINTER_KEEPOUT.md: beam exit (no front ring),
                   button window (between the rings), pocket-clip slot (rear ring), open tail.
  v3_lever.stl     clip on the servo's crank (r_link) + a bar that crosses behind the pointer's
                   tail and runs forward along its +y side + an arm with an M3 adjusting screw
                   that meets the button. Rigid: an elastic leaf (as irc2026 A') was ruled out
                   by the user (12/03); the pressing depth is set with the screw, the ON angle
                   in software.
  v3_assembly.stl, v3_preview.png, v3_camera.png, v3_parts.json

What comes off the gripper: the second crank, the two inner bars and the two finger pads (as v2).
OFF is the vendor's default (r_joint 0 = 500 pulses); opening the crank by Q_ON swings the screw
onto the button. Closing only moves it away.

Run (Isaac container, as v1 / v2):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v3/make_laser_v3.py'

Gripper sizes come from the vendor's meshes (via draw_v1.py); pointer sizes from the irc2026 A'
drawing (POINTER_KEEPOUT.md). Nothing is measured, printed or fitted.
"""
import contextlib
import io
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from manifold3d import Manifold
from scipy.spatial import Delaunay

HERE = Path(__file__).resolve().parent
src = (HERE.parent / "v1" / "draw_v1.py").read_text().split("# ---- the drawing")[0].replace("print(json.dumps(num, indent=1))", "")
src = src.replace('(HERE / "v1_numbers.json").write_text(json.dumps(num, indent=1))', "")
G = {"__file__": str(HERE.parent / "v1" / "draw_v1.py"), "__name__": "draw_v1"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "draw_v1.py", "exec"), G)
placed, T_link, PALM, ROOT = G["placed"], G["T_link"], G["PALM"], G["ROOT"]
REMOVED = ["l_link", "r_in_link", "l_in_link", "r_out_link", "l_out_link"]

# ---- gripper (vendor meshes, as v1 / v2)
SERVO_X1, SERVO_Y, SERVO_Z1 = 28.7, (-13.0, 23.5), 48.9
BAR_T, BAR_W = 3.0, 10.0
# ---- pointer (POINTER_KEEPOUT.md; nominal, not measured)
LASER_D, LASER_L = 13.0, 90.0
BTN_FROM_FRONT, BTN_WIN = 43.0, (39.5, 46.5)
CLIP_FROM_FRONT, CLIP_W, CLIP_H = 45.0, 6.0, 3.5     # clip on the -x side (90 deg from the button, as drawn)
BTN_H = 0.5                                           # button above the body (assumed)
# ---- layout
Z_TAIL = 66.0                        # 9.8 mm in front of the palm's tab (USB plug room: see README)
Z_FRONT = Z_TAIL + LASER_L
Z_BTN = Z_FRONT - BTN_FROM_FRONT


def zf(d):                            # distance from the pointer's front -> z
    return Z_FRONT - d


BORE, WALL, LIP_T, EXIT_R = 13.8, 2.4, 1.5, 4.5
r_in, r_out = BORE / 2, BORE / 2 + WALL
# two rings only: a front ring (and the spine running out to it) hid the spot from the arm camera,
# which looks along the tool from the servo (+x) side; the set screw holds the pointer axially
RINGS = {"rear": (Z_TAIL + 2.0, Z_TAIL + 14.0), "middle": (zf(36.0), zf(26.0))}
LIP_T = 0.0
# ---- switching (r_joint, rad)
Q_OFF, Q_ON = 0.0, 0.05
Q_LO = -0.55
PRESS = 0.8                           # screw tip into the button top at Q_ON (set with the screw)
OVER = 0.7                            # most the tip may go past that (2 pulses; sets Q_MAX)
FIT, BAR_FIT = 0.3, 0.1
CLIP_Z, CRADLE_Z1 = (14.0, 21.0), 32.0
TAP = 1.4
SEG = 96
T_ON = T_link("r_link", Q_ON)


def box(x, y, z):
    return Manifold.cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]).translate([x[0], y[0], z[0]])


def cyl(axis, c, r, span, seg=48):
    m = Manifold.cylinder(span[1] - span[0], r, r, seg)
    if axis == "x":
        return m.rotate([0.0, 90.0, 0.0]).translate([span[0], c[1], c[2]])
    if axis == "y":
        return m.rotate([-90.0, 0.0, 0.0]).translate([c[0], span[0], c[2]])
    return m.translate([c[0], c[1], span[0]])


def moved(m, T):
    return m.transform(np.asarray(T, float)[:3, :4])


def corners(b):
    return np.array([[b[0][i], b[1][j], b[2][k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)


def tf(P, T):
    return P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


# ---- holder (gripper_link frame)
top = SERVO_X1 + FIT
y0, y1 = SERVO_Y[0] - FIT, SERVO_Y[1] + FIT
NECK0 = SERVO_Z1 + FIT
H_BOXES = [
    ((top, top + 3.0), (y0 - 4.0, y1 + 4.0), (20.0, NECK0)),        # plate on the servo's top face
    ((20.0, top + 3.0), (y0 - 4.0, y0), (20.0, NECK0)),             # lip, -y side
    ((20.0, top + 3.0), (y1, y1 + 4.0), (20.0, NECK0)),             # lip, +y side, two clamp screws
    ((6.5, top + 3.0), (-10.0, 10.0), (NECK0, NECK0 + 5.0)),        # neck down the servo's front face
    ((6.5, 12.5), (-4.0, 4.0), (NECK0, zf(26.0))),                  # spine over the pointer (+x), out to the middle ring
]
holder = Manifold()
for b in H_BOXES:
    holder += box(*b)
for span in RINGS.values():
    holder += cyl("z", (0.0, 0.0), r_out, span, SEG)
holder -= cyl("z", (0.0, 0.0), r_in, (Z_TAIL - 1.0, Z_FRONT), SEG)                 # the pointer's seat, open at the tail (USB)
CLIP_SLOT = ((-r_out - 1.0, -r_in + 0.5), (-CLIP_W / 2 - 0.5, CLIP_W / 2 + 0.5), (Z_TAIL - 1.0, zf(CLIP_FROM_FRONT) + 1.0))
holder -= box(*CLIP_SLOT)                                                         # pocket-clip slot (rear ring)
zm = sum(RINGS["middle"]) / 2
holder -= cyl("y", (0, 0, zm), TAP, (-r_out - 1.0, -r_in + 1.0))                  # M3 x 6 set screw, middle ring (-y)
for z in (28.0, 42.0):
    holder -= cyl("y", (24.5, 0, z), TAP, (y1 - 1, y1 + 5))                       # M3 x 8 clamp screws on the servo's side

pointer = cyl("z", (0.0, 0.0), LASER_D / 2, (Z_TAIL, Z_FRONT), 48)
CLIP_BOX = ((-LASER_D / 2 - CLIP_H, -LASER_D / 2 + 0.5), (-CLIP_W / 2, CLIP_W / 2), (Z_TAIL, zf(CLIP_FROM_FRONT)))
pointer += box(*CLIP_BOX)

# ---- lever: clip on the crank (crank frame, as v2) + bar + screw arm (gripper frame at ON)
CLIP_BOXES_C = [
    ((-5.2, BAR_T + 1.6), (-8.0, -BAR_W / 2 - BAR_FIT), CLIP_Z),
    ((-5.2, -BAR_FIT), (-8.0, BAR_W / 2 + BAR_FIT), CLIP_Z),
    ((BAR_T + BAR_FIT, BAR_T + 1.6), (-BAR_W / 2 - BAR_FIT - 0.1, 2.0), CLIP_Z),
    ((-5.2, -BAR_FIT), (-BAR_W / 2 - BAR_FIT, BAR_W / 2 + BAR_FIT), (CLIP_Z[1] - 0.5, CRADLE_Z1)),
    ((-5.2, 2.0), (-BAR_W / 2 - BAR_FIT - 2.4, -BAR_W / 2 - BAR_FIT + 0.1), (CLIP_Z[1] - 0.5, CRADLE_Z1)),
    ((-5.2, 2.0), (BAR_W / 2 + BAR_FIT - 0.1, BAR_W / 2 + BAR_FIT + 2.4), (CLIP_Z[1] - 0.5, CRADLE_Z1)),
]
TIP_Y = LASER_D / 2 + BTN_H - PRESS                                           # the screw's tip at ON
YB1 = TIP_Y + 5.5                                                             # the arm's face; the screw sticks out 5.5
KEEL_A_C = ((-5.2, -BAR_FIT), (-5.0, 5.0), (CRADLE_Z1 - 4.0, CRADLE_Z1))
# The arm camera looks along the tool from the -x side (camera at x -40.6, y -2.8, z 6.3 in
# gripper_link): a bar crossing under the pointer near the button (first try) hid the spot. So the
# lever crosses BEHIND the tail (between the palm's tab, z 56.2, and the tail, z 66), then climbs
# forward along the pointer's +y side and comes down onto the button from above. When the crank
# closes everything moves sideways where nothing is (behind the tail, beside the pointer).
U1_G = ((-18.0, -10.0), (-22.0, -14.0), (57.5, 64.0))                   # behind the tail, -y side
U2_G = ((-18.0, -10.0), (16.0, 24.0), (57.5, 64.0))                    # behind the tail, +y side (USB plug stays free on the axis)
ARM_G = ((-4.0, 25.0), (YB1, YB1 + 12.0), (Z_BTN - 4.0, Z_BTN + 4.0))       # across the pointer's +y side to the screw (12 long for it)
U3_G = ARM_G
hulls_pts = [np.vstack([tf(corners(KEEL_A_C), T_ON), corners(U1_G)]), np.vstack([corners(U1_G), corners(U2_G)]),
             np.vstack([corners(U2_G), corners(((17.0, 25.0), (YB1, YB1 + 8.0), ARM_G[2]))])]
POST_G = U3_G
lever_g = Manifold()
for b in CLIP_BOXES_C:
    lever_g += moved(box(*b), T_ON)
for hp in hulls_pts:
    lever_g += Manifold.hull_points(hp.tolist())
lever_g += box(*ARM_G)
lever_g -= cyl("y", (0.0, 0, Z_BTN), TAP, (YB1 - 1.0, YB1 + 8.5))               # M3 x 16 adjusting screw: thread in the first 8 mm
lever_g -= cyl("y", (0.0, 0, Z_BTN), 1.7, (YB1 + 8.0, YB1 + 13.0))
lever_g -= moved(cyl("x", (0, 0.5, sum(CLIP_Z) / 2), TAP, (-6.0, 0.5)), T_ON)   # M3 x 6 clamps the crank bar
lever_c = moved(lever_g, np.linalg.inv(T_ON))


def lever_at(q):
    return moved(lever_c, T_link("r_link", q))


# ---- files
def write_stl(m, path, title):
    mesh = m.to_mesh()
    v, t = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32), np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as f:
        f.write(title.encode().ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        for nn, tt in zip(n, tri):
            f.write(struct.pack("<12fH", *nn, *tt.reshape(-1), 0))
    lo, hi = v.min(0), v.max(0)
    return {"file": path.name, "volume_cm3": round(float(m.volume()) / 1000, 2),
            "size_mm": [round(float(x), 1) for x in hi - lo], "bodies": len(m.decompose())}


def on_bed(m):
    lo = np.asarray(m.to_mesh().vert_properties)[:, :3].min(0)
    return m.translate([-float(lo[0]), -float(lo[1]), -float(lo[2])])


def tris_of(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]


def dense(tris, n=3):
    w = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
    return np.einsum("kw,twd->tkd", w, tris).reshape(-1, 3)


def depth_boxes(P, boxes):
    d = np.full(len(P), -1e9)
    for b in boxes:
        lo, hi = np.array([v[0] for v in b]), np.array([v[1] for v in b])
        d = np.maximum(d, np.minimum(P - lo, hi - P).min(1))
    return d


def depth_holder(P):
    d = depth_boxes(P, H_BOXES)
    rr = np.hypot(P[:, 0], P[:, 1])
    for a, b in RINGS.values():
        d = np.maximum(d, np.minimum(np.minimum(r_out - rr, P[:, 2] - a), b - P[:, 2]))
    return d


HULLS = [Delaunay(hp) for hp in hulls_pts]


def depth_lever_g(P):
    d = np.maximum(depth_boxes(tf(P, np.linalg.inv(T_ON)), CLIP_BOXES_C), depth_boxes(P, [ARM_G]))
    inside = np.zeros(len(P), bool)
    for h in HULLS:
        inside |= h.find_simplex(P) >= 0
    return np.maximum(d, np.where(inside, 0.5, -1e9))


def lever_gap(P_g, q):
    return float(-depth_lever_g(tf(P_g, T_ON @ np.linalg.inv(T_link("r_link", q)))).max())


# how far the screw's tip goes past the button top, by crank angle
c_on = np.array([0.0, TIP_Y, Z_BTN])


def tip_at(q):
    M = T_link("r_link", q) @ np.linalg.inv(T_ON)
    return M[:3, :3] @ c_on + M[:3, 3]


def press(q):
    return float(LASER_D / 2 + BTN_H - tip_at(q)[1])


R_TIP = float(np.hypot(*(c_on - T_ON[:3, 3])[1:]))
Q_MAX = round(Q_ON + OVER / R_TIP, 3)
qs = np.round(np.arange(Q_LO, Q_MAX + 1e-6, 0.01), 3)

out = {"frame": "gripper_link, mm",
       "r_joint_rad": {"off (vendor default, 500 pulses)": Q_OFF, "on": Q_ON, "never_above (tip %.1f mm past ON)" % OVER: Q_MAX,
                       "never_below": Q_LO},
       "r_joint_pulses (direction +1, 500 = 0 rad, 1000 = 240 deg)": {k: round(500 + v / (math.radians(240) / 1000))
                                                                       for k, v in (("off", Q_OFF), ("on", Q_ON), ("max", Q_MAX), ("min", Q_LO))},
       "removed_links": REMOVED}
out["v3_holder"] = write_stl(on_bed(holder.rotate([0.0, 90.0, 0.0])), HERE / "v3_holder.stl", "ROSpider laser end effector v3 holder, mm")
out["v3_lever"] = write_stl(on_bed(lever_c), HERE / "v3_lever.stl", "ROSpider laser end effector v3 lever, mm")
out["v3_assembly"] = write_stl(holder + lever_g, HERE / "v3_assembly.stl", "ROSpider laser end effector v3 at ON, mm")

# ---- checks over the allowed range
palm_pts, holder_pts, ptr_pts = dense(PALM), dense(tris_of(holder), 2), dense(tris_of(pointer), 2)
gaps = {"lever_to_palm": (1e9, 0), "lever_to_holder": (1e9, 0), "lever_arm_to_pointer (the screw is not modelled)": (1e9, 0),
        "crank_to_holder": (1e9, 0), "crank_to_pointer_and_clip": (1e9, 0)}
ptr_boxes_depth = lambda P: np.maximum(np.minimum(np.minimum(LASER_D / 2 - np.hypot(P[:, 0], P[:, 1]), P[:, 2] - Z_TAIL), Z_FRONT - P[:, 2]),  # noqa: E731
                                       depth_boxes(P, [CLIP_BOX]))
for q in qs:
    cr = dense(placed("r_link", q))
    for k, g in (("lever_to_palm", lever_gap(palm_pts, q)), ("lever_to_holder", lever_gap(holder_pts, q)),
                 ("lever_arm_to_pointer (the screw is not modelled)", lever_gap(ptr_pts, q)),
                 ("crank_to_holder", float(-depth_holder(cr).max())), ("crank_to_pointer_and_clip", float(-ptr_boxes_depth(cr).max()))):
        if g < gaps[k][0]:
            gaps[k] = (round(g, 2), float(q))
out["smallest_gap_mm over the allowed range (crank angle there; negative = overlap)"] = gaps
out["holder_to_palm_mm (saddle fit %.1f on purpose)" % FIT] = round(float(-depth_holder(palm_pts).max()), 2)
out["usb_room_behind_the_tail_mm"] = round(Z_TAIL - 56.2, 1)
E, F_BTN = 2500.0, None
out["screw"] = {"tip_past_button_top_mm": {f"{q:.3f}": round(press(q), 2) for q in (Q_LO, Q_OFF, Q_ON, Q_MAX)},
                "travel_per_pulse_mm": round(R_TIP * math.radians(240) / 1000, 2),
                "radius_from_crank_axis_mm": round(R_TIP, 1),
                "note": "rigid: past the button's own travel the servo pushes with up to the stall force"}
F_stall = 1180.0 / R_TIP
keel_len = float(np.linalg.norm(corners(U3_G).mean(0) - tf(corners(KEEL_A_C), T_ON).mean(0)))
out["strength_if_the_servo_stalls (%.0f N at the screw)" % F_stall] = {
    "bar_MPa (8 x 6.5 at the waypoints, %.0f mm, as one straight beam: an upper bound)" % keel_len: round(F_stall * keel_len / (6.5 * 8.0 ** 2 / 6), 1),
    "note": "keep the command inside the range above; a soft cap on the screw's tip (rubber, heat-shrink) adds a little give"}
links = {l.get("name"): l for l in ET.parse(ROOT / "src/rsp_description/urdf/rospider.urdf").getroot().findall("link")}
out["mass_g"] = {"removed_links_urdf": round(sum(float(links[n].find("inertial/mass").get("value")) for n in REMOVED) * 1000, 1),
                 "holder_solid_pla": round(holder.volume() / 1000 * 1.24, 1), "lever_solid_pla": round(lever_g.volume() / 1000 * 1.24, 1),
                 "pointer_assumed": 30.0}
out["tool"] = {"laser_axis": "the tool axis (x = 0, y = 0 in gripper_link)", "exit_z_gripper_link_mm": Z_FRONT,
               "exit_z_link5_mm": Z_FRONT + 3.5}

# ---- camera (as check_v1.py / v2)
import cv2  # noqa: E402
sys.path.insert(0, str(ROOT / "src/rsp_arm"))
from rsp_arm.kinematics import Arm  # noqa: E402
URDF = ROOT / "src/rsp_description/urdf/rospider.urdf"
W, H, HFOV = 640, 400, 1.288
FPX = W / 2 / math.tan(HFOV / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2


def T_arm(arm, q):
    p, R = arm.fk(q)
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p
    return M


C_G = np.linalg.inv(T_arm(Arm(URDF, tip="depth_cam_frame"), np.zeros(5))) @ T_arm(Arm(URDF, tip="gripper_link"), np.zeros(5))


def to_cam(tris_mm):
    P = tris_mm.reshape(-1, 3) / 1000.0
    return (P @ C_G[:3, :3].T + C_G[:3, 3]).reshape(-1, 3, 3)


def mask_of(tris_mm):
    m = np.zeros((H, W), np.uint8)
    Tc = to_cam(tris_mm)
    Tc = Tc[(Tc[:, :, 2] > 0.005).all(1)]
    uv = np.stack([FPX * Tc[:, :, 0] / Tc[:, :, 2] + CX, FPX * Tc[:, :, 1] / Tc[:, :, 2] + CY], -1)
    for t in np.round(uv).astype(np.int32):
        cv2.fillConvexPoly(m, t, 1)
    return m.astype(bool)


def blocked(tris_mm, target_mm):
    Tc = to_cam(tris_mm)
    d = (C_G[:3, :3] @ (np.asarray(target_mm, float) / 1000.0)) + C_G[:3, 3]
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
    return [round(float(FPX * p[0] / p[2] + CX), 1), round(float(FPX * p[1] / p[2] + CY), 1)]


scene = np.concatenate([PALM, placed("r_link", Q_ON), tris_of(holder), tris_of(lever_g), tris_of(pointer)])
full_gripper = np.concatenate([PALM] + [placed(ln, -0.43) for ln in ["r_link"] + REMOVED])
masks = {"v3_on": mask_of(scene), "gripper_as_is": mask_of(full_gripper)}
out["camera"] = {"picture_hidden_pct": {k: round(float(m.mean() * 100), 1) for k, m in masks.items()},
                 "hidden_rows": {k: [int(np.flatnonzero(m.any(1)).min()), int(np.flatnonzero(m.any(1)).max())] for k, m in masks.items()}}
spot = {}
for d in (10, 20, 30, 50, 80):
    p = [0.0, 0.0, Z_FRONT + LIP_T + d]
    u = pix(p)
    spot[d] = {"pixel": u, "in_picture": bool(0 <= u[0] < W and 0 <= u[1] < H), "seen": not blocked(scene, p)}
out["camera"]["spot_by_distance_ahead_of_the_exit_mm"] = spot
seam = {}
for d in (40, 50, 60):
    ok = [(not blocked(scene, [0.0, y, Z_FRONT + LIP_T + d])) and 0 <= pix([0.0, y, Z_FRONT + LIP_T + d])[0] < W
          and 0 <= pix([0.0, y, Z_FRONT + LIP_T + d])[1] < H for y in np.arange(-60, 60.1, 2.0)]
    seam[d] = round(100.0 * float(np.mean(ok)), 1)
out["camera"]["seam_line_+-60mm_across_the_spot_seen_pct"] = seam
img = np.full((H, W, 3), 255, np.uint8)
img[masks["gripper_as_is"]] = (215, 215, 215)
img[masks["v3_on"]] = (43, 121, 232)
for d, s in spot.items():
    if s["in_picture"]:
        cv2.circle(img, (int(s["pixel"][0]), int(s["pixel"][1])), 4, (40, 160, 40) if s["seen"] else (0, 0, 220), -1)
cv2.putText(img, "v3 at ON (orange) over the gripper as it is (grey); spot 10..80 mm ahead (green seen, red hidden)",
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1)
cv2.imwrite(str(HERE / "v3_camera.png"), img)
(HERE / "v3_parts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- preview
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

fig = plt.figure(figsize=(17, 8.5))
for i, (el, az, ttl) in enumerate(((22, -62, "from the crank side"), (28, 118, "from the other side (screw on the button)"), (-25, -150, "from the camera's side, below"))):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    grip = np.concatenate([PALM, placed("r_link", Q_ON)])
    for tr, col, a in ((grip[:: max(1, len(grip) // 9000)], "#b9bdc4", 0.35), (tris_of(pointer), "#f4e04d", 0.9),
                       (tris_of(holder), "#e8792b", 0.95), (tris_of(lever_g), "#2f6fb5", 0.95)):
        ax.add_collection3d(Poly3DCollection(tr[:, :, [1, 2, 0]], facecolor=col, edgecolor="none" if a < 0.5 else (0, 0, 0, 0.15), linewidths=0.2, alpha=a))
    ax.set_xlim(-50, 40); ax.set_ylim(0, 170); ax.set_zlim(-30, 40)
    ax.set_box_aspect((90, 170, 70)); ax.view_init(elev=el, azim=az)
    ax.set_xlabel("y"); ax.set_ylabel("z (tool)"); ax.set_zlabel("x (servo side)"); ax.set_title(ttl, fontsize=10)
fig.suptitle("Laser end effector v3 at ON (r_joint %.2f): holder (orange), lever with M3 screw arm (blue), pointer + clip (yellow), palm + servo + crank (grey)" % Q_ON, fontsize=12)
fig.savefig(HERE / "v3_preview.png", dpi=110, bbox_inches="tight", facecolor="white")
print("wrote", HERE / "v3_preview.png")
