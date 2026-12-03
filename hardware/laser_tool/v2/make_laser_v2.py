#!/usr/bin/env python3
"""Laser end effector v2: the gripper's fingers removed, the pointer on the tool axis, the
gripper's servo (the arm's last motor, ID 24) presses the button through a lever on its crank.

  v2_bracket.stl   saddle over the servo's case + neck + tower + tube holding the pointer ON the
                   tool axis (v0/v1: 14 mm off it, beside the finger bars that are now gone)
  v2_lever.stl     clip on the servo's crank (r_link) + keel under the crank + post with the M3
                   adjusting screw that meets the pointer's side button
  v2_assembly.stl  both on the gripper at the ON angle (gripper_link frame, mm); to look at only
  v2_preview.png, v2_camera.png, v2_parts.json

What stays on the arm: the gripper's palm frame with its servo (gripper_link) and the crank
(r_link, screwed to the servo's horn). What comes off: l_link, r_in_link, l_in_link, r_out_link,
l_out_link (the second crank, the two inner bars and the two finger pads).

OFF is the vendor's default angle: r_joint 0 rad = 500 pulses, which the vendor's start pose and
walking arm pose send at every boot. Opening the crank by 0.10 rad swings the screw onto the
button (on the pointer's +y side); closing only moves the lever away. A first layout (lever on the
-y side, pressing by closing from 0.40) jammed the screw 14 mm into the pointer at 0 rad, so every
vendor start would have stalled the servo against it.

Run (Isaac container's Python: manifold3d from data/pydeps, OpenCV and matplotlib from the image):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v2/make_laser_v2.py'

Every gripper size comes from the vendor's meshes (via draw_v1.py), not from the real gripper.
Nothing has been printed or fitted. The pointer is the nominal 13 x 90 mm one (irc2026) and its
button place (5-15 mm from the tail, on the side) is assumed.
"""
import contextlib
import io
import json
import math
import struct
import sys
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
placed, T_link, PALM, ROOT, mesh_of = G["placed"], G["T_link"], G["PALM"], G["ROOT"], G["mesh_of"]
REMOVED = ["l_link", "r_in_link", "l_in_link", "r_out_link", "l_out_link"]

# ---- from the meshes (as v1)
SERVO_X1, SERVO_Y, SERVO_Z1 = 28.7, (-13.0, 23.5), 48.9
BAR_T, BAR_W = 3.0, 10.0
PALM_TAB_Z1 = 56.2                 # the palm's thin front tab (x -1.8..-0.2, y +-9.6) ends here
# ---- the design's numbers
LASER_D, LASER_L = 13.0, 90.0
BORE, WALL = 14.0, 2.4
TAIL_Z = 59.0                      # pointer's tail (seat floor 57..59, in front of the palm's tab)
TUBE_Z = (57.0, 103.0)
EXIT_Z = TAIL_Z + LASER_L
BUTTON = (5.0, 15.0)               # assumed: side button this far from the tail
PUSH_Z = TAIL_Z + 10.0
PRESS = 0.8                        # screw tip past the pointer's surface at Q_ON (set with the screw)
Q_OFF, Q_ON, Q_MAX = 0.0, 0.10, 0.13      # r_joint [rad]; OFF = the vendor's default 500 pulses; never above Q_MAX
Q_LO = -0.55                              # never below: 0.9 mm clear here; at -0.66 (the old pads' stop) the lever
Q_CHECK_LO = -0.66                        # touches the bracket (0.26 mm), so the range is checked down to there
FIT, BAR_FIT = 0.3, 0.1
CLIP_Z = (14.0, 21.0)              # along the crank bar from its axis (free of the palm, as v1)
CRADLE_Z1 = 32.0
TAP, CLEAR = 1.4, 1.7
SEG = 96
r_in, r_out = BORE / 2, BORE / 2 + WALL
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


# ---- bracket (gripper_link frame)
top = SERVO_X1 + FIT
y0, y1 = SERVO_Y[0] - FIT, SERVO_Y[1] + FIT
NECK0 = SERVO_Z1 + FIT
B_BOXES = [
    ((top, top + 3.0), (y0 - 4.0, y1 + 4.0), (20.0, NECK0)),        # plate on the servo's top face
    ((20.0, top + 3.0), (y0 - 4.0, y0), (20.0, NECK0)),             # lip, -y side
    ((20.0, top + 3.0), (y1, y1 + 4.0), (20.0, NECK0)),             # lip, +y side, two clamp screws
    ((5.0, top + 3.0), (-10.0, 10.0), (NECK0, NECK0 + 5.0)),        # neck down the servo's front face
    ((5.0, 14.0), (-6.0, 6.0), (NECK0, TUBE_Z[0] + 14.0)),          # tower from the neck onto the tube
    ((r_in + 1.0, 14.0), (-3.0, 3.0), (TUBE_Z[0], 95.0)),          # rib along the top of the tube
]
B_TUBE = ((0.0, 0.0), r_out, TUBE_Z)
bracket = Manifold()
for b in B_BOXES:
    bracket += box(*b)
bracket += cyl("z", (0.0, 0.0), r_out, TUBE_Z, SEG)
bracket -= cyl("z", (0.0, 0.0), r_in, (TAIL_Z, TUBE_Z[1] + 1), SEG)               # the pointer's seat
bracket -= cyl("z", (0.0, 0.0), 3.0, (NECK0 - 1, TAIL_Z + 1))                     # push the pointer out from behind
WIN = ((-4.5, 4.5), (2.0, r_out + 1.0), (PUSH_Z - 10.0, PUSH_Z + 8.0))
bracket -= box(*WIN)                                                              # window toward the lever (+y)
bracket -= cyl("y", (0, 0, 92.0), TAP, (-r_out - 1.0, -r_in + 1.0))               # M3 x 6 holds the pointer (-y side)
for z in (28.0, 42.0):
    bracket -= cyl("y", (24.5, 0, z), TAP, (y1 - 1, y1 + 5))                      # M3 x 8 clamp screws on the servo's side

# ---- lever: clip on the crank (crank frame: x up from the bar's lower face, y across, z along it from the axis)
CLIP_BOXES_C = [
    ((-5.2, BAR_T + 1.6), (-8.0, -BAR_W / 2 - BAR_FIT), CLIP_Z),               # spine round the bar's outer edge
    ((-5.2, -BAR_FIT), (-8.0, BAR_W / 2 + BAR_FIT), CLIP_Z),                   # lower jaw (carries the load)
    ((BAR_T + BAR_FIT, BAR_T + 1.6), (-BAR_W / 2 - BAR_FIT - 0.1, 2.0), CLIP_Z),   # upper jaw, thin: the palm is above it (0.1 into the spine)
    ((-5.2, -BAR_FIT), (-BAR_W / 2 - BAR_FIT, BAR_W / 2 + BAR_FIT), (CLIP_Z[1] - 0.5, CRADLE_Z1)),   # cradle under the bar
    ((-5.2, 2.0), (-BAR_W / 2 - BAR_FIT - 2.4, -BAR_W / 2 - BAR_FIT + 0.1), (CLIP_Z[1] - 0.5, CRADLE_Z1)),  # walls beside the
    ((-5.2, 2.0), (BAR_W / 2 + BAR_FIT - 0.1, BAR_W / 2 + BAR_FIT + 2.4), (CLIP_Z[1] - 0.5, CRADLE_Z1)),   # bar: the pad links are gone
]
TIP = np.array([0.0, LASER_D / 2 - PRESS, PUSH_Z])                  # the screw's tip at ON (gripper frame), +y side
YB1 = TIP[1] + 5.5                                                    # the arm ends here; the screw sticks out 5.5
POST_G = ((-23.0, 4.0), (YB1, YB1 + 12.0), (PUSH_Z - 4.0, PUSH_Z + 4.0))  # post + arm, one block (gripper frame, at ON): 12 long for the screw
KEEL_A_C = ((-5.2, -BAR_FIT), (-5.0, 5.0), (CRADLE_Z1 - 4.0, CRADLE_Z1))  # keel start: the cradle's end (crank frame)
KEEL_M_G = ((-23.0, -14.0), (-19.0, -10.0), (PUSH_Z - 14.0, PUSH_Z - 5.0))  # waypoint before the tube: drop below it (9 x 9)
KEEL_B_G = ((-23.0, -14.0), (YB1, YB1 + 9.0), (PUSH_Z - 4.0, PUSH_Z + 4.0))  # keel end: under the post (gripper frame)
keel_pts_g = np.vstack([tf(corners(KEEL_A_C), T_ON), corners(KEEL_M_G)])      # cradle -> waypoint (under the crank)
keel2_pts_g = np.vstack([corners(KEEL_M_G), corners(KEEL_B_G)])               # waypoint -> post (under the tube, 4.6 below it)

lever_g = Manifold()
for b in CLIP_BOXES_C:
    lever_g += moved(box(*b), T_ON)
lever_g += Manifold.hull_points(keel_pts_g.tolist())
lever_g += Manifold.hull_points(keel2_pts_g.tolist())
lever_g += box(*POST_G)
lever_g -= moved(cyl("x", (0, 0.5, sum(CLIP_Z) / 2), TAP, (-6.0, 0.5)), T_ON)    # M3 x 6 from below clamps the bar
lever_g -= cyl("y", (TIP[0], 0, TIP[2]), TAP, (YB1 - 1, YB1 + 8.5))             # the adjusting screw cuts its thread in the first 8 mm
lever_g -= cyl("y", (TIP[0], 0, TIP[2]), CLEAR, (YB1 + 8.0, POST_G[1][1] + 1))
lever_c = moved(lever_g, np.linalg.inv(T_ON))                                      # the part in the crank's own frame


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
    return {"file": path.name, "triangles": int(len(tri)), "volume_cm3": round(float(m.volume()) / 1000, 2),
            "size_mm": [round(float(x), 1) for x in hi - lo], "bodies": len(m.decompose())}


def on_bed(m):
    lo = np.asarray(m.to_mesh().vert_properties)[:, :3].min(0)
    return m.translate([-float(lo[0]), -float(lo[1]), -float(lo[2])])


out = {"frame": "gripper_link, mm", "r_joint_rad": {"off (vendor default 500 pulses)": Q_OFF, "on": Q_ON, "never_above": Q_MAX,
                                                    "never_below": Q_LO, "checked_down_to": Q_CHECK_LO},
       "removed_links": REMOVED}
# printing: bracket with the plate's outer face on the bed; lever with the post's -y face on the bed
out["v2_bracket"] = write_stl(on_bed(bracket.rotate([0.0, 90.0, 0.0])), HERE / "v2_bracket.stl", "ROSpider laser end effector v2 bracket, mm")
out["v2_lever"] = write_stl(on_bed(lever_c.rotate([90.0, 0.0, 0.0])), HERE / "v2_lever.stl", "ROSpider laser end effector v2 lever, mm")
out["v2_assembly"] = write_stl(bracket + lever_g, HERE / "v2_assembly.stl", "ROSpider laser end effector v2 assembly at ON, mm")


# ---- checks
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


def depth_bracket(P):
    d = depth_boxes(P, B_BOXES)
    rr = np.hypot(P[:, 0], P[:, 1])
    dt = np.minimum(np.minimum(r_out - rr, P[:, 2] - TUBE_Z[0]), TUBE_Z[1] - P[:, 2])
    return np.maximum(d, dt)


HULLS = [Delaunay(keel_pts_g), Delaunay(keel2_pts_g)]


def depth_lever_g(P):
    """Lever at ON, gripper frame. Boxes exactly; the keel by inside / outside only (inside = +0.5)."""
    d = np.maximum(depth_boxes(tf(P, np.linalg.inv(T_ON)), CLIP_BOXES_C), depth_boxes(P, [POST_G]))
    inside = np.zeros(len(P), bool)
    for h in HULLS:
        inside |= h.find_simplex(P) >= 0
    return np.maximum(d, np.where(inside, 0.5, -1e9))


def lever_gap_to(P_g_at_q, q):
    """Points (gripper frame, at crank angle q) against the lever at q: bring them into the lever's ON pose."""
    M = T_ON @ np.linalg.inv(T_link("r_link", q))
    return float(-depth_lever_g(tf(P_g_at_q, M)).max())


qs = np.round(np.arange(Q_LO, Q_MAX + 1e-6, 0.01), 3)
# gaps over the allowed range [Q_LO, Q_MAX]; the row for Q_CHECK_LO is reported separately below
palm_pts = dense(PALM)
crank_pts = {q: dense(placed("r_link", q)) for q in qs}
gaps = {"lever_to_palm": (1e9, None), "lever_to_bracket": (1e9, None), "crank_to_bracket": (1e9, None)}
br_pts = dense(tris_of(bracket), 2)
for q in qs:
    for k, g in (("lever_to_palm", lever_gap_to(palm_pts, q)), ("lever_to_bracket", lever_gap_to(br_pts, q)),
                 ("crank_to_bracket", float(-depth_bracket(crank_pts[q]).max()))):
        if g < gaps[k][0]:
            gaps[k] = (round(g, 2), float(q))
out["smallest_gap_mm (and the crank angle there; negative = overlap; boxes exact, keel inside/outside only)"] = gaps
out["bracket_to_palm_mm (the saddle sits on the servo case on purpose, fit %.1f)" % FIT] = round(float(-depth_bracket(palm_pts).max()), 2)
vol = {}
for q in (Q_CHECK_LO, Q_LO, Q_OFF, Q_ON, Q_MAX):
    vol[f"{q:.2f}"] = round(float((bracket ^ lever_at(q)).volume()), 2)
out["gaps_at_full_close_%.2f_mm" % Q_CHECK_LO] = {"lever_to_bracket": round(lever_gap_to(br_pts, Q_CHECK_LO), 2),
                                                  "lever_to_palm": round(lever_gap_to(palm_pts, Q_CHECK_LO), 2)}
out["lever_bracket_overlap_mm3 (the screw's tip is not modelled: it goes through the window)"] = vol
surf = LASER_D / 2


def tip_at(q):
    M = T_link("r_link", q) @ np.linalg.inv(T_ON)
    return M[:3, :3] @ TIP + M[:3, 3]


out["screw"] = {"tip_past_pointer_surface_mm": {f"{q:.2f}": round(float(surf - tip_at(q)[1]), 2) for q in (Q_LO, -0.2, Q_OFF, Q_ON, Q_MAX, 0.2, 0.3)},
                "travel_per_0.01rad_mm": round(float(np.linalg.norm(tip_at(Q_ON + 0.01) - TIP)), 2),
                "tip_radius_from_crank_axis_mm": round(float(np.hypot(*(TIP - T_ON[:3, 3])[1:])), 1)}

# ---- strength (hand formulas; assumed loads, PLA numbers as check_v1.py)
R_TIP = out["screw"]["tip_radius_from_crank_axis_mm"]
lev_h = float(TIP[0] - T_ON[0, 3])                        # screw above the bar's lower face [mm]
st = {}
for name, Fn in (("button 5 N", 5.0), ("servo stall %.0f N (1.18 N m at the tip)" % (1180.0 / R_TIP), 1180.0 / R_TIP)):
    jaw = Fn * lev_h / ((CLIP_Z[1] - CLIP_Z[0]) * 5.1 ** 2 / 6)
    keel_len = float(np.linalg.norm(corners(KEEL_B_G).mean(0) - tf(corners(KEEL_A_C), T_ON).mean(0)))
    keel = Fn * keel_len / (9.0 * 9.0 ** 2 / 6)           # 9 x 9 at the waypoint, the whole length as the arm
    st[name] = {"clip_lower_jaw_MPa": round(jaw, 1), "keel_MPa (9 x 9, %.0f mm lever)" % keel_len: round(keel, 1)}
out["strength (PLA ~45 MPa along layers, ~25 across)"] = st

# ---- mass (solid parts at PLA 1.24 g/cm3: an upper bound; the removed links from the URDF)
import xml.etree.ElementTree as ET  # noqa: E402
links = {l.get("name"): l for l in ET.parse(ROOT / "src/rsp_description/urdf/rospider.urdf").getroot().findall("link")}
m_removed = sum(float(links[n].find("inertial/mass").get("value")) for n in REMOVED) * 1000
out["mass_g"] = {"removed_links_urdf": round(m_removed, 1), "bracket_solid_pla": round(bracket.volume() / 1000 * 1.24, 1),
                 "lever_solid_pla": round(lever_g.volume() / 1000 * 1.24, 1), "pointer_assumed": 30.0,
                 "stays (palm + servo + crank, urdf)": round((float(links["gripper_link"].find("inertial/mass").get("value"))
                                                             + float(links["r_link"].find("inertial/mass").get("value"))) * 1000, 1)}
out["tool"] = {"laser_axis": "the tool axis (x = 0, y = 0 in gripper_link), wrist roll does not move the spot",
               "exit_z_gripper_link_mm": EXIT_Z, "exit_z_link5_mm": EXIT_Z + 3.5}

# ---- camera (as check_v1.py): picture hidden, spot visible
import cv2  # noqa: E402
sys.path.insert(0, str(ROOT / "src/rsp_arm"))
from rsp_arm.kinematics import Arm  # noqa: E402
URDF = ROOT / "src/rsp_description/urdf/rospider.urdf"
W, H, HFOV = 640, 400, 1.288
F = W / 2 / math.tan(HFOV / 2)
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
    uv = np.stack([F * Tc[:, :, 0] / Tc[:, :, 2] + CX, F * Tc[:, :, 1] / Tc[:, :, 2] + CY], -1)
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
    return [round(float(F * p[0] / p[2] + CX), 1), round(float(F * p[1] / p[2] + CY), 1)]


pointer = cyl("z", (0.0, 0.0), LASER_D / 2, (TAIL_Z, EXIT_Z), 48)
scene = {q: np.concatenate([PALM, placed("r_link", q), tris_of(bracket), tris_of(lever_at(q)), tris_of(pointer)]) for q in (Q_ON, Q_OFF)}
full_gripper = np.concatenate([PALM] + [placed(ln, -0.43) for ln in ["r_link"] + REMOVED])
masks = {"v2_on": mask_of(scene[Q_ON]), "v2_off": mask_of(scene[Q_OFF]), "gripper_as_is": mask_of(full_gripper)}
out["camera"] = {"picture_hidden_pct": {k: round(float(m.mean() * 100), 1) for k, m in masks.items()},
                 "hidden_rows": {k: [int(np.flatnonzero(m.any(1)).min()), int(np.flatnonzero(m.any(1)).max())] for k, m in masks.items()}}
spot = {}
for d in (10, 15, 20, 30, 50, 80):
    p = [0.0, 0.0, EXIT_Z + d]
    u = pix(p)
    spot[d] = {"pixel": u, "in_picture": bool(0 <= u[0] < W and 0 <= u[1] < H), "seen": not blocked(scene[Q_ON], p)}
out["camera"]["spot_by_distance_ahead_of_the_exit_mm"] = spot
seam = {}
for d in (40, 50, 60):
    ys = np.arange(-60, 60.1, 2.0)
    ok = [(not blocked(scene[Q_ON], [0.0, y, EXIT_Z + d])) and 0 <= pix([0.0, y, EXIT_Z + d])[0] < W
          and 0 <= pix([0.0, y, EXIT_Z + d])[1] < H for y in ys]
    seam[d] = round(100.0 * float(np.mean(ok)), 1)
out["camera"]["seam_line_+-60mm_across_the_spot_seen_pct (by distance ahead of the exit)"] = seam
img = np.full((H, W, 3), 255, np.uint8)
img[masks["gripper_as_is"]] = (215, 215, 215)
img[masks["v2_on"]] = (43, 121, 232)
for d, s in spot.items():
    if s["in_picture"]:
        cv2.circle(img, (int(s["pixel"][0]), int(s["pixel"][1])), 4, (40, 160, 40) if s["seen"] else (0, 0, 220), -1)
cv2.putText(img, "v2 at ON (orange) over the gripper as it is (grey); spot 10..80 mm ahead (green seen, red hidden)",
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1)
cv2.imwrite(str(HERE / "v2_camera.png"), img)

(HERE / "v2_parts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- preview
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

fig = plt.figure(figsize=(17, 8.5))
for i, (el, az, ttl) in enumerate(((22, -62, "from the crank side"), (28, 118, "from the other side"), (88, -90, "from the servo side, straight down"))):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    grip = np.concatenate([PALM, placed("r_link", Q_ON)])
    for tr, col, a in ((grip[:: max(1, len(grip) // 9000)], "#b9bdc4", 0.35), (tris_of(pointer), "#f4e04d", 0.9),
                       (tris_of(bracket), "#e8792b", 0.95), (tris_of(lever_g), "#2f6fb5", 0.95)):
        ax.add_collection3d(Poly3DCollection(tr[:, :, [1, 2, 0]], facecolor=col, edgecolor="none" if a < 0.5 else (0, 0, 0, 0.15), linewidths=0.2, alpha=a))
    ax.set_xlim(-50, 40); ax.set_ylim(0, 160); ax.set_zlim(-30, 40)
    ax.set_box_aspect((90, 160, 70)); ax.view_init(elev=el, azim=az)
    ax.set_xlabel("y"); ax.set_ylabel("z (tool)"); ax.set_zlabel("x (servo side)"); ax.set_title(ttl, fontsize=10)
fig.suptitle("Laser end effector v2 at ON (r_joint %.2f): fingers removed; bracket (orange), lever (blue), pointer (yellow), palm + servo + crank (grey)" % Q_ON, fontsize=12)
fig.savefig(HERE / "v2_preview.png", dpi=110, bbox_inches="tight", facecolor="white")
print("wrote", HERE / "v2_preview.png")
