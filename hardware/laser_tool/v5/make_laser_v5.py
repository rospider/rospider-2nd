#!/usr/bin/env python3
"""Laser end effector v5 = v4 made assemblable. The pointer goes in FROM THE SIDE and is locked
with screws (user, 12/03): v4 could not take the pointer at all (stop lip in front, the wrist plate
4 mm behind the tail).

  v5_carrier.stl   as v4 (base plate on the wrist, top spine, servo cradle beside the pointer), but
                   the three rings are U-shaped, open on the -y side (away from the servo). The
                   pointer slides in sideways; an M3 x 20 screw across the mouth of the rear and of
                   the middle ring keeps it in. The front ring keeps its stop lip (U-shaped too).
  v5_sleeve.stl    as v4 (on the end of the servo's crank, M3 adjusting screw under the button)
  v5_assembly.stl, v5_preview.png, v5_camera.png, v5_parts.json (with the assembly checks)

Assembly order (checked step by step below, "assembly" in v5_parts.json):
  1. carrier onto the wrist (link5): the screw heads are reached through the ring bores
  2. servo into the cradle from above (world up = -x), horn toward the pointer; two cable ties
  3. crank onto the horn, bar forward (vendor default 500 = OFF); horn screw from the -y side
  4. turn the crank down (about 369 pulses, or by hand unpowered), slide the sleeve onto the bar's
     end, M3 x 6 grub screw; back to 500
  5. pointer in from the -y side, button down, front face against the lip; M3 x 20 lock screws
     across the rear and middle rings (from above); M3 set screw on top of the middle ring
  6. command ON (548), turn the adjusting screw up until the laser lights, back to OFF
  Charging: undo the two lock screws, slide the pointer out sideways (the holder stays on).

Frame and everything else as v4 (gripper_link, mm, +x = world down, camera above at x -40.6).
Nothing is measured, printed or fitted; the wrist screw pattern is a PLACEHOLDER.

Run (Isaac container):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v5/make_laser_v5.py'
"""
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from manifold3d import Manifold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src/rsp_arm"))
from rsp_arm.kinematics import Arm  # noqa: E402

URDF = ROOT / "src/rsp_description/urdf/rospider.urdf"

# ---- pointer (POINTER_KEEPOUT.md, nominal)
LASER_D, LASER_L = 13.0, 90.0
BTN_FROM_FRONT, BTN_H = 43.0, 0.5
CLIP_FROM_FRONT, CLIP_W, CLIP_H = 45.0, 6.0, 3.5
# ---- servo HX-12H (hardware.yaml) and its crank (vendor mesh)
SERVO_L, SERVO_W, SERVO_T, SERVO_M = 35.2, 31.0, 26.2, 36.3      # length, width, height (along the shaft), g
SHAFT_FROM_END = 16.6
BAR_T, BAR_W, BAR_R = 3.0, 10.0, 35.0                            # crank bar: thickness, width, reach from the shaft
HORN_R, HORN_GAP = 10.0, 5.5                                     # horn disc radius; case face to the bar's near face
# ---- layout (gripper_link, mm)
Z_TAIL = 9.0                                                     # pointer tail; the base plate is z 0..4
Z_FRONT = Z_TAIL + LASER_L
Z_BTN = Z_FRONT - BTN_FROM_FRONT
BORE, WALL, LIP_T, EXIT_R = 13.8, 2.4, 1.5, 4.5
r_in, r_out = BORE / 2, BORE / 2 + WALL
RINGS = {"rear": (Z_TAIL + 1.0, Z_TAIL + 9.0), "middle": (Z_FRONT - 36.0, Z_FRONT - 26.0), "front": (Z_FRONT - 17.0, Z_FRONT + LIP_T)}
Y_CASE = r_out + 0.3                                             # the servo case's horn face (beside the rings)
Y_BAR = (Y_CASE - HORN_GAP - BAR_T, Y_CASE - HORN_GAP)           # the crank bar's faces
R_PRESS = 24.0                                                   # screw from the shaft, along the bar
PRESS = 0.8
TIP_X = LASER_D / 2 + BTN_H - PRESS                              # screw tip at ON (pressing up = -x)
SHAFT = np.array([16.0, Y_CASE, Z_BTN - math.sqrt(R_PRESS ** 2 - (16.0 - TIP_X) ** 2)])
Q_OFF, Q_ON, Q_LO = 0.0, 0.20, -0.55                             # r_joint [rad]; default 500 pulses = OFF
OVER = 0.7
TAP, CLEAR = 1.4, 1.7
SEG = 96
RPT = math.radians(240.0) / 1000


def box(x, y, z):
    return Manifold.cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]).translate([x[0], y[0], z[0]])


def cyl(axis, c, r, span, seg=48):
    m = Manifold.cylinder(span[1] - span[0], r, r, seg)
    if axis == "x":
        return m.rotate([0.0, 90.0, 0.0]).translate([span[0], c[1], c[2]])
    if axis == "y":
        return m.rotate([-90.0, 0.0, 0.0]).translate([c[0], span[0], c[2]])
    return m.translate([c[0], c[1], span[0]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# crank frame: origin on the shaft, r along the bar, the bar's width along w, y unchanged. At ON
# the bar points from the shaft to the screw tip; opening the servo (q up) swings the tip up (-x).
TIP_ON = np.array([TIP_X, 0.0, Z_BTN])
# the crank is re-fitted on the horn so that at ON its bar runs straight forward (below the pointer):
# pointing it at the button put its far end (35 mm) up into the pointer. The tip's path only
# depends on where the tip is, not on the bar's angle.
r_dir_on = np.array([0.0, 0.0, 1.0])
w_dir_on = np.cross([0.0, 1.0, 0.0], r_dir_on)                  # in the x-z plane, perpendicular to the bar


def crank_T(q):
    """crank frame (columns: r, w, y; origin = shaft) at servo angle q, as a 4x4."""
    R = roty(q - Q_ON)            # rotation about +y: q up moves the tip toward -x (up)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = R @ r_dir_on, R @ w_dir_on, [0, 1, 0], SHAFT
    if np.dot(np.cross(R @ r_dir_on, [0, 1, 0]), [1, 0, 0]) > 0:   # keep the tip moving up as q grows
        pass
    return T


# check the sense: q up must move the tip toward -x
_d = (crank_T(Q_ON + 0.01) @ np.linalg.inv(crank_T(Q_ON)) @ np.append(TIP_ON, 1.0))[:3] - TIP_ON
if _d[0] > 0:
    def crank_T(q, _f=crank_T):   # noqa: F811
        return _f(2 * Q_ON - q)


def tf(P, T):
    return P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def in_crank(m, q):
    return m.transform(crank_T(q)[:3, :4])


# ---- the servo and its crank (models, for the checks and the pictures)
servo_box = box((SHAFT[0] - SERVO_W / 2, SHAFT[0] + SERVO_W / 2), (Y_CASE, Y_CASE + SERVO_T),
                (SHAFT[2] - (SERVO_L - SHAFT_FROM_END), SHAFT[2] + SHAFT_FROM_END))
horn = cyl("y", SHAFT, HORN_R, (Y_BAR[1], Y_CASE))
YB = (Y_BAR[0] - SHAFT[1], Y_BAR[1] - SHAFT[1])                             # the bar's faces in the crank frame (origin on the shaft)
bar_c = box((-6.0, BAR_R), (-BAR_W / 2, BAR_W / 2), YB)                    # crank frame (r, w, y)

# ---- sleeve on the crank's end (crank frame), with the adjusting screw (gripper frame at ON)
SLEEVE_R = (14.0, 27.0)                     # ends before the middle ring (z 63)
sleeve_c = box(SLEEVE_R, (-BAR_W / 2 - 2.0, BAR_W / 2 + 2.0), (YB[0] - 2.0, YB[1] + 2.0))
sleeve_c -= box((SLEEVE_R[0] - 1, SLEEVE_R[1] + 1), (-BAR_W / 2 - 0.15, BAR_W / 2 + 0.15), (YB[0] - 0.15, YB[1] + 0.15))
sleeve = in_crank(sleeve_c, Q_ON)
BOSS = ((TIP_X + 5.5, TIP_X + 15.5), (-4.0, Y_BAR[1] + 2.0), (Z_BTN - 4.0, Z_BTN + 4.0))
sleeve += box(*BOSS)
sleeve -= cyl("x", (0, 0.0, Z_BTN), TAP, (BOSS[0][0] - 1.0, BOSS[0][0] + 8.5))          # M3 x 16 adjusting screw, up
sleeve -= cyl("x", (0, 0.0, Z_BTN), CLEAR, (BOSS[0][0] + 8.0, BOSS[0][1] + 1.0))
mid = crank_T(Q_ON) @ np.array([(SLEEVE_R[0] + SLEEVE_R[1]) / 2 + 3.0, 0.0, YB[1] + 2.0, 1.0])
sleeve -= cyl("y", mid[:3], TAP, (Y_BAR[1] - 0.5, Y_BAR[1] + 2.5))                         # M3 x 6 grub screw onto the bar
sleeve_c_all = sleeve.transform(np.linalg.inv(crank_T(Q_ON))[:3, :4])


def sleeve_at(q):
    return in_crank(sleeve_c_all, q)


# ---- carrier (gripper_link frame)
X_TOP = -r_out - 3.5                                            # the spine's top (world up)
C_BOXES = [
    ((X_TOP, SHAFT[0] + SERVO_W / 2 + 2.0), (-9.2, Y_CASE + SERVO_T + 2.0), (0.0, 4.0)),     # base plate on the wrist
    ((X_TOP, -r_out + 1.5), (-3.0, 3.0), (0.0, Z_FRONT + LIP_T)),                              # spine on top of the pointer
    ((SHAFT[0] + SERVO_W / 2, SHAFT[0] + SERVO_W / 2 + 2.0), (Y_CASE, Y_CASE + SERVO_T + 2.0),  # servo cradle: floor
     (servo_box.bounding_box()[2] if False else SHAFT[2] - (SERVO_L - SHAFT_FROM_END), SHAFT[2] + SHAFT_FROM_END)),
    ((SHAFT[0] - SERVO_W / 2, SHAFT[0] + SERVO_W / 2 + 2.0), (Y_CASE + SERVO_T, Y_CASE + SERVO_T + 2.0),   # outer wall
     (0.0, SHAFT[2] + SHAFT_FROM_END)),
    ((-r_out + 1.0, SHAFT[0] - SERVO_W / 2 + 0.5), (-3.0, Y_CASE + 0.5), (0.0, 4.0)),        # (base plate covers it; kept for clarity)
    ((SHAFT[0] - SERVO_W / 2, SHAFT[0] + SERVO_W / 2 + 2.0), (Y_CASE, Y_CASE + SERVO_T + 2.0),  # rear wall to the base
     (0.0, SHAFT[2] - (SERVO_L - SHAFT_FROM_END))),
]
carrier = Manifold()
for b in C_BOXES:
    carrier += box(*b)
for span in RINGS.values():
    carrier += cyl("z", (0.0, 0.0), r_out, span, SEG)
carrier -= cyl("z", (0.0, 0.0), r_in, (Z_TAIL - 1.0, Z_FRONT), SEG)                 # pointer seat; the tail end is open
carrier -= cyl("z", (0.0, 0.0), EXIT_R, (Z_FRONT - 1.0, Z_FRONT + LIP_T + 1.0), SEG)  # beam exit through the stop lip
# rings open on the -y side (U): the pointer slides in sideways. Arms on the rear and middle rings
# carry an M3 x 20 lock screw across the mouth (clearance in the top arm, thread in the bottom arm).
LOCK_Y, ARM_Y = -(r_in + 1.7), -(r_in + 4.6)
LOCKED = ("rear", "middle")
for name, (a, b) in RINGS.items():
    carrier -= box((-r_in, r_in), (-r_out - 6.0, 0.0), (a - 0.5, b + 0.5))
    if name in LOCKED:
        carrier += box((-r_out, -r_in), (ARM_Y, 0.0), (a, b))                       # top arm (to the spine)
        carrier += box((r_in, r_in + 4.6), (ARM_Y, 0.0), (a, b))                    # bottom arm, thick for the thread
        zc = (a + b) / 2
        carrier -= cyl("x", (0, LOCK_Y, zc), CLEAR, (-r_out - 1.0, -r_in + 0.1))
        carrier -= cyl("x", (0, LOCK_Y, zc), TAP, (r_in - 0.1, r_in + 5.0))
# the stop lip keeps only its top and bottom arcs (|x| > 5.6, still over the pointer's 6.5 mm face):
# a straight driver from the front reaches the wrist screws through the gap
carrier -= box((-5.6, 5.6), (-r_out - 6.0, r_out + 1.0), (Z_FRONT - 0.5, Z_FRONT + LIP_T + 1.0))
zm = sum(RINGS["middle"]) / 2
carrier -= cyl("x", (0, 0, zm), TAP, (X_TOP - 1.0, -r_in + 1.0))                     # M3 set screw from the top (middle ring)
for z in (SHAFT[2] - 8.0, SHAFT[2] + 8.0):                                          # zip-tie slots over the servo (outer wall)
    carrier -= box((SHAFT[0] - 4.0, SHAFT[0] + 4.0), (Y_CASE + SERVO_T - 1.0, Y_CASE + SERVO_T + 3.0), (z - 1.5, z + 1.5))
WRIST_HOLES = ((-3.0, -3.0), (-3.0, 3.0), (3.0, -3.0), (3.0, 3.0))   # PLACEHOLDER (measure!): inside the ring bores so a driver reaches them
for (x, y) in WRIST_HOLES:
    carrier -= cyl("z", (x, y, 0), 1.3, (-1.0, 5.0))
carrier -= cyl("y", SHAFT, HORN_R + 1.5, (Y_CASE - 2.0, Y_CASE + 1.0))               # room for the horn at the case face

pointer = cyl("z", (0.0, 0.0), LASER_D / 2, (Z_TAIL, Z_FRONT), 48)
CLIP_BOX = ((-CLIP_W / 2, CLIP_W / 2), (-LASER_D / 2 - CLIP_H, -LASER_D / 2 + 0.5), (Z_TAIL, Z_FRONT - CLIP_FROM_FRONT))   # assumed on -y
pointer += box(*CLIP_BOX)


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


out = {"frame": "gripper_link, mm (+x = world down in the walking pose)",
       "r_joint_rad": {"off (vendor default)": Q_OFF, "on": Q_ON, "never_below": Q_LO},
       "shaft_mm": [round(float(v), 1) for v in SHAFT]}
out["v5_carrier"] = write_stl(on_bed(carrier), HERE / "v5_carrier.stl", "ROSpider laser end effector v5 carrier, mm")
out["v5_sleeve"] = write_stl(on_bed(sleeve_c_all), HERE / "v5_sleeve.stl", "ROSpider laser end effector v5 sleeve, mm")
out["v5_assembly"] = write_stl(carrier + sleeve, HERE / "v5_assembly.stl", "ROSpider laser end effector v5 at ON, mm")


# ---- screw travel and the allowed range
def tip_at(q):
    M = crank_T(q) @ np.linalg.inv(crank_T(Q_ON))
    return M[:3, :3] @ TIP_ON + M[:3, 3]


def press(q):
    return float(LASER_D / 2 + BTN_H - tip_at(q)[0])


R_TIP = float(np.linalg.norm(TIP_ON - SHAFT))
Q_MAX = round(Q_ON + OVER / R_TIP, 3)
out["r_joint_rad"]["never_above"] = Q_MAX
out["r_joint_pulses (500 = 0 rad, direction to be set when the crank is re-fitted)"] = {
    k: round(500 + v / RPT) for k, v in (("off", Q_OFF), ("on", Q_ON), ("max", Q_MAX), ("min", Q_LO))}
out["screw"] = {"tip_past_button_top_mm": {f"{q:.3f}": round(press(q), 2) for q in (Q_LO, Q_OFF, Q_ON, Q_MAX)},
                "push_direction_from_straight_up_deg": round(math.degrees(math.atan2(abs((TIP_ON - SHAFT)[0]), abs((TIP_ON - SHAFT)[2]))), 1),
                "travel_per_pulse_mm": round(R_TIP * RPT, 2)}


# ---- clearances over the range (Manifold intersections; volumes in mm3, 0 = clear)
def overlap(a, b):
    return round(float((a ^ b).volume()), 2)


qs = np.round(np.arange(Q_LO, Q_MAX + 1e-6, 0.05).tolist() + [Q_ON, Q_MAX], 3)
worst = {"sleeve_vs_carrier": 0.0, "sleeve_vs_pointer_without_screw": 0.0, "crank_vs_carrier": 0.0, "crank_vs_pointer": 0.0,
         "sleeve_vs_servo": 0.0}
for q in qs:
    s_q, b_q = sleeve_at(q), in_crank(bar_c, q)
    for k, v in (("sleeve_vs_carrier", overlap(s_q, carrier)), ("sleeve_vs_pointer_without_screw", overlap(s_q, pointer)),
                 ("crank_vs_carrier", overlap(b_q, carrier)), ("crank_vs_pointer", overlap(b_q, pointer)),
                 ("sleeve_vs_servo", overlap(s_q, servo_box))):
        worst[k] = max(worst[k], v)
out["overlap_mm3 over the range (0 = clear)"] = worst
out["static_overlaps_mm3"] = {"servo_vs_carrier (cradle walls touch on purpose)": overlap(servo_box, carrier),
                              "servo_vs_pointer": overlap(servo_box, pointer), "horn_vs_pointer": overlap(horn, pointer),
                              "horn_vs_carrier": overlap(horn, carrier)}

# ---- assembly checks (Manifold overlap volumes, mm3; 0 = the step can be done along that path)
def moved_by(m, v):
    return m.translate([float(v[0]), float(v[1]), float(v[2])])


def driver(axis, c, span, r=2.5):
    return cyl(axis, c, r, span)


asm = {}
# 1. wrist screws: a 5 mm driver straight along +z from each hole, before anything else is in
asm["1_wrist_screw_driver_vs_carrier"] = max(overlap(driver("z", (x, y, 0), (5.0, 150.0)), carrier) for x, y in WRIST_HOLES)
# 2. servo into the cradle from above (-x), crank not yet on
asm["2_servo_drop_in_from_above_vs_carrier"] = max(overlap(moved_by(servo_box, (-d, 0, 0)), carrier) for d in np.arange(0.0, 46.0, 1.0))
# 3. horn screw: a driver along +y from the -y side to the bar's near face, at the shaft
asm["3_horn_screw_driver_vs_carrier"] = overlap(driver("y", SHAFT, (-80.0, Y_BAR[0] - 0.2)), carrier)
# 4. sleeve slid onto the bar's end with the crank turned down (Q_LO)
sl = [in_crank(sleeve_c_all.translate([float(d), 0.0, 0.0]), Q_LO) for d in np.arange(0.0, 26.0, 1.0)]
asm["4_sleeve_slide_on_at_q%.2f_vs_carrier" % Q_LO] = max(overlap(m, carrier) for m in sl)
asm["4_sleeve_slide_on_vs_servo"] = max(overlap(m, servo_box) for m in sl)
asm["4_turn_back_to_off: see the range check above (0 = clear)"] = worst["sleeve_vs_carrier"]
# 5. pointer in from -y at OFF (crank and sleeve on, the adjusting screw backed off)
stuff_off = carrier + servo_box + in_crank(bar_c, Q_OFF) + sleeve_at(Q_OFF) + horn
asm["5_pointer_slide_in_from_-y_vs_everything (0..35 mm)"] = max(overlap(moved_by(pointer, (0, -d, 0)), stuff_off) for d in np.arange(0.0, 36.0, 1.0))
asm["5_lock_screw_driver_from_above_vs_carrier"] = max(overlap(driver("x", (0, LOCK_Y, sum(RINGS[n]) / 2), (-90.0, -r_out - 0.2)), carrier) for n in LOCKED)
asm["5_pointer_held: lock screw axis to the pointer's surface, mm"] = round(-LOCK_Y - 1.5 - LASER_D / 2, 2)
asm["6_adjusting_screw_driver_from_below_vs_carrier_and_servo"] = overlap(driver("x", (0, 0.0, Z_BTN), (BOSS[0][1] + 0.5, 90.0)), carrier + servo_box)
out["assembly"] = asm

# ---- mass, centre of mass, gravity torques on the wrist joints
PLA = 1.24e-3                      # g / mm3, solid (upper bound)
items = {"carrier (solid PLA)": (carrier.volume() * PLA, None, carrier), "sleeve (solid PLA)": (sleeve.volume() * PLA, None, sleeve),
         "servo HX-12H": (SERVO_M, np.array([SHAFT[0], Y_CASE + SERVO_T / 2, SHAFT[2] + SHAFT_FROM_END - SERVO_L / 2]), None),
         "crank (urdf r_link)": (2.1, SHAFT + 15.0 * r_dir_on, None),
         "pointer (assumed)": (30.0, np.array([0.0, 0.0, (Z_TAIL + Z_FRONT) / 2]), None), "screws": (3.0, np.array([5.0, 0, Z_BTN]), None)}


def centroid(m):
    t = tris_of(m)
    v6 = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    return (v6[:, None] * (t[:, 0] + t[:, 1] + t[:, 2])).sum(0) / (4.0 * v6.sum())


M_new, C_new = 0.0, np.zeros(3)
for k, (m, c, man) in items.items():
    c = centroid(man) if man is not None else c
    M_new += m; C_new += m * c
C_new /= M_new
links = {l.get("name"): l for l in ET.parse(URDF).getroot().findall("link")}


def inert(n):
    i = links[n].find("inertial")
    return float(i.find("mass").get("value")) * 1000, np.array([float(x) for x in i.find("origin").get("xyz").split()]) * 1000


m_old, c_old = inert("gripper_link")          # palm + servo; the finger links add ~14 g further forward (not placed here)
fing = sum(inert(n)[0] for n in ("r_link", "l_link", "r_in_link", "l_in_link", "r_out_link", "l_out_link"))
M_old, C_old = m_old + fing, (m_old * c_old + fing * np.array([0.0, 0.0, 60.0])) / (m_old + fing)


def T_arm(tip):
    p, R = Arm(URDF, tip=tip).fk(np.zeros(5))
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p * 1000
    return M


Tg = T_arm("gripper_link")
axes = {}
for jn, child in (("joint4", "link4"), ("joint5", "link5"), ("joint3", "link3")):
    j = [j for j in ET.parse(URDF).getroot().findall("joint") if j.get("name") == jn][0]
    a = np.array([float(x) for x in j.find("axis").get("xyz").split()])
    Tc = np.linalg.inv(Tg) @ T_arm(child)
    axes[jn] = (Tc[:3, 3], Tc[:3, :3] @ a / np.linalg.norm(a))


def lever(c, axis):
    p, a = axis
    d = c - p
    return float(np.linalg.norm(d - np.dot(d, a) * a))


out["mass_and_balance"] = {
    "v5_total_g": round(M_new, 1), "v5_com_gripper_frame_mm": [round(float(v), 1) for v in C_new],
    "old_gripper_g (urdf, fingers closed)": round(M_old, 1), "old_com_mm (fingers taken at z 60)": [round(float(v), 1) for v in C_old],
    "worst_gravity_torque_Nm (mass x g x distance from the joint axis)": {
        jn: {"v5": round(M_new / 1000 * 9.81 * lever(C_new, ax) / 1000, 3), "old_gripper": round(M_old / 1000 * 9.81 * lever(C_old, ax) / 1000, 3)}
        for jn, ax in axes.items()},
    "servo_limits_Nm": {"joint3, joint4, joint5 (HX-12H)": 1.18},
    "parts_g": {k: round(v[0], 1) for k, v in items.items()}}
out["tool"] = {"laser_axis": "the tool axis (x = 0, y = 0)", "exit_z_gripper_link_mm": Z_FRONT + LIP_T, "exit_z_link5_mm": Z_FRONT + LIP_T + 3.5}

# ---- camera (as v2 / v3)
import cv2  # noqa: E402
W, H, HFOV = 640, 400, 1.288
FPX = W / 2 / math.tan(HFOV / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2
C_G = np.linalg.inv(T_arm("depth_cam_frame")) @ Tg
C_G[:3, 3] /= 1000.0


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


scene = np.concatenate([tris_of(carrier), tris_of(sleeve), tris_of(pointer), tris_of(servo_box), tris_of(horn), tris_of(in_crank(bar_c, Q_ON))])
mask = mask_of(scene)
ex = Z_FRONT + LIP_T
spot = {d: {"pixel": pix([0, 0, ex + d]), "seen": not blocked(scene, [0, 0, ex + d])} for d in (10, 20, 30, 50, 80, 120)}
seam = {d: round(100.0 * float(np.mean([(not blocked(scene, [0.0, y, ex + d])) and 0 <= pix([0.0, y, ex + d])[0] < W
                                         and 0 <= pix([0.0, y, ex + d])[1] < H for y in np.arange(-60, 60.1, 2.0)])), 1) for d in (50, 80, 120)}
rows = np.flatnonzero(mask.any(1))
out["camera"] = {"picture_hidden_pct": round(float(mask.mean() * 100), 1),
                 "hidden_rows": [int(rows.min()), int(rows.max())] if len(rows) else None,
                 "spot_seen_by_distance_ahead_of_the_exit_mm": {k: v["seen"] for k, v in spot.items()},
                 "seam_+-60mm_seen_pct": seam}
img = np.full((H, W, 3), 255, np.uint8)
img[mask] = (43, 121, 232)
for d, s in spot.items():
    u = s["pixel"]
    if 0 <= u[0] < W and 0 <= u[1] < H:
        cv2.circle(img, (int(u[0]), int(u[1])), 4, (40, 160, 40) if s["seen"] else (0, 0, 220), -1)
cv2.putText(img, "v5 at ON (orange); spot 10..120 mm ahead of the exit (green seen, red hidden)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
cv2.imwrite(str(HERE / "v5_camera.png"), img)
(HERE / "v5_parts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- preview (world up = -x drawn up)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

fig = plt.figure(figsize=(18, 7))
parts = ((tris_of(servo_box), "#5b6470", 0.9), (tris_of(horn), "#5b6470", 0.9), (tris_of(in_crank(bar_c, Q_ON)), "#2f6fb5", 0.9),
         (tris_of(pointer), "#f4e04d", 0.9), (tris_of(carrier), "#e8792b", 0.95), (tris_of(sleeve), "#1d9a4a", 0.95))
for i, (el, az, ttl) in enumerate(((15, -60, "front-left, world view (camera would be above)"), (15, 60, "front-right: servo beside, crank under the button"),
                                   (0, -90, "from the side (z forward to the right, up = world up)"))):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    for tr, col, a in parts:
        # plot as (z forward, y side, -x up)
        ax.add_collection3d(Poly3DCollection(np.stack([tr[:, :, 2], tr[:, :, 1], -tr[:, :, 0]], -1), facecolor=col, edgecolor=(0, 0, 0, 0.12), linewidths=0.2, alpha=a))
    ax.set_xlim(-5, 115); ax.set_ylim(-30, 50); ax.set_zlim(-40, 25)
    ax.set_box_aspect((120, 80, 65)); ax.view_init(elev=el, azim=az)
    ax.set_xlabel("z forward"); ax.set_ylabel("y"); ax.set_zlabel("up"); ax.set_title(ttl, fontsize=10)
fig.suptitle("Laser end effector v5 at ON: carrier (orange), sleeve with M3 screw (green), servo (grey), its crank (blue), pointer (yellow)", fontsize=12)
fig.savefig(HERE / "v5_preview.png", dpi=105, bbox_inches="tight", facecolor="white")
print("wrote", HERE / "v5_preview.png")
