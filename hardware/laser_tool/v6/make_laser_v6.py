#!/usr/bin/env python3
"""Laser end effector v6: v5 with the review's fixes (check_v5.py, 12/03), built around the REAL crank.

Fixes over v5:
  1. the crank's gear sector (radius 15.3 mm, the teeth that meshed with the removed second crank)
     ran into the pointer: the servo now sits on the -y side, so the teeth face down and the
     smooth side of the hub (radius ~12.5) faces the pointer, with the shaft 20 mm below the axis
  2. wrist roll vs the camera: reported as the roll range that stays clear (one side is blocked)
  3. fits: 0.3 mm around the servo
  4. no cable ties over the horn: the servo slides into a tube-shaped cradle from the front and an
     M3 screw through the outer wall stops it
  5. windows in the cradle's outer and rear walls for the servo cable (connector place unknown)
  6. lock screws into M3 nuts in hex pockets (removed at every charge)
  7. the sleeve is bolted through the crank bar's own hole (30 mm from the shaft), M2.5 + nut
  8. adjusting screw: headless M3 x 16 + jam nut
The pointer slides in from the +y side (U rings open on +y), as v5 but mirrored.

  v6_carrier.stl, v6_sleeve.stl, v6_assembly.stl, v6_preview.png, v6_camera.png, v6_parts.json

Frame: gripper_link, mm: z = tool axis forward, +x = world DOWN in the walking pose (camera above at
x -40.6), y sideways. Nothing is measured, printed or fitted; the wrist screw pattern and the servo
connector are unknown (PLACEHOLDER / windows).

Run (Isaac container):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v6/make_laser_v6.py'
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
from manifold3d import CrossSection, FillRule, Manifold

HERE = Path(__file__).resolve().parent
src1 = (HERE.parent / "v1" / "draw_v1.py").read_text().split("# ---- the drawing")[0].replace("print(json.dumps(num, indent=1))", "")
src1 = src1.replace('(HERE / "v1_numbers.json").write_text(json.dumps(num, indent=1))', "")
D = {"__file__": str(HERE.parent / "v1" / "draw_v1.py"), "__name__": "draw_v1"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src1, "draw_v1.py", "exec"), D)
ROOT = D["ROOT"]
sys.path.insert(0, str(ROOT / "src/rsp_arm"))
from rsp_arm.kinematics import Arm  # noqa: E402
URDF = ROOT / "src/rsp_description/urdf/rospider.urdf"

# ---- pointer (POINTER_KEEPOUT.md, nominal)
LASER_D, LASER_L, BTN_FROM_FRONT, BTN_H = 13.0, 90.0, 43.0, 0.5
CLIP_FROM_FRONT, CLIP_W, CLIP_H = 45.0, 6.0, 3.5
# ---- servo HX-12H (hardware.yaml) and the real crank (vendor mesh)
SERVO_L, SERVO_W, SERVO_T, SERVO_M = 35.2, 31.0, 26.2, 36.3
SHAFT_FROM_FRONT = 16.6            # shaft from the case's front end (vendor mesh: 16.6 / 18.6)
HUB_R_SMOOTH, HUB_R_TEETH = 12.5, 15.3
HORN_R, HORN_GAP = 10.0, 5.5       # horn disc; case face to the crank's near face
CRANK_HOLE_R, CRANK_HOLE_D = 30.0, 3.0
FIT = 0.3
# ---- layout
Z_TAIL = 9.0
Z_FRONT = Z_TAIL + LASER_L
Z_BTN = Z_FRONT - BTN_FROM_FRONT
BORE, WALL, LIP_T = 13.8, 2.4, 1.5
r_in, r_out = BORE / 2, BORE / 2 + WALL
RINGS = {"rear": (Z_TAIL + 1.0, Z_TAIL + 9.0), "middle": (Z_FRONT - 36.0, Z_FRONT - 26.0), "front": (Z_FRONT - 17.0, Z_FRONT + LIP_T)}
LOCKED = ("rear", "middle")
SIDE_OPEN = +1                     # rings open toward +y (the servo is on -y)
Y_FACE = -(r_out + 3.7)            # servo case's horn face (y); 3.7 out so the crank bar clears the adjusting screw's nut
Y_NEAR, Y_FAR = Y_FACE + HORN_GAP + 3.0, Y_FACE + HORN_GAP   # crank's faces: pointer side, servo side
SX = 20.0                          # shaft below the axis (world down): hub top 7.5 = pointer + 1.0
R_TIP = 26.0
PRESS = 0.8
TIP = np.array([LASER_D / 2 + BTN_H - PRESS, 0.0, Z_BTN])
SHAFT = np.array([SX, Y_FACE, Z_BTN - math.sqrt(R_TIP ** 2 - (SX - TIP[0]) ** 2)])
Q_OFF, Q_ON, Q_LO = 0.0, 0.19, -0.55
OVER = 0.7
TAP, CLEAR, TAP25, CLEAR25 = 1.4, 1.7, 1.05, 1.4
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


def hexpocket(axis, c, span, across_flats=5.5 + 0.3):
    return cyl(axis, c, across_flats / math.sqrt(3), span, 6)


def roty(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4); T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return T


def tf(P, T):
    return P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


# ---- the real crank in its own frame (x = thickness 0..3, toward the servo; y = width, teeth on +y; z = along the bar)
T_own = D["mesh_of"]("r_link") * 1000.0
polys = []
for t in T_own[:, :, [1, 2]]:
    a = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])
    if abs(a) > 1e-6:
        polys.append(t.tolist() if a > 0 else t[::-1].tolist())
crank_xs = CrossSection(polys, FillRule.Positive)            # in (own y, own z)
crank_own = crank_xs.extrude(3.0)                              # solid (X, Y, Z) = (own y, own z, own x)
# own -> world at ON: own x -> -y (toward the servo), own y -> +x (teeth down), own z -> +z (bar forward)
OWN_ON = np.eye(4)
OWN_ON[:3, 0], OWN_ON[:3, 1], OWN_ON[:3, 2] = [1, 0, 0], [0, 0, 1], [0, -1, 0]   # solid axes X=own y, Y=own z, Z=own x
OWN_ON[:3, 3] = [SHAFT[0], Y_NEAR, SHAFT[2]]
SENSE = 1.0


def crank_T(q):
    """solid crank frame -> world at servo angle q (rotation about the shaft, parallel to y)."""
    R = roty(SENSE * (q - Q_ON))
    Tq = np.eye(4); Tq[:3, 3] = SHAFT
    Ti = np.eye(4); Ti[:3, 3] = -SHAFT
    return Tq @ R @ Ti @ OWN_ON


def moved_q(m_world_at_on, q):
    return m_world_at_on.transform((crank_T(q) @ np.linalg.inv(crank_T(Q_ON)))[:3, :4])


def tip_at(q):
    return tf(TIP[None, :], crank_T(q) @ np.linalg.inv(crank_T(Q_ON)))[0]


if tip_at(Q_ON + 0.01)[0] > TIP[0]:          # q up must lift the tip (-x)
    SENSE = -1.0
crank = crank_own.transform(crank_T(Q_ON)[:3, :4])            # world, at ON

# ---- servo (box) and horn disc
servo = box((SX - SERVO_W / 2, SX + SERVO_W / 2), (Y_FACE - SERVO_T, Y_FACE), (SHAFT[2] - (SERVO_L - SHAFT_FROM_FRONT), SHAFT[2] + SHAFT_FROM_FRONT))
horn = cyl("y", SHAFT, HORN_R, (Y_FACE, Y_FAR))
sb = servo.bounding_box()
S_X, S_Y, S_Z = (sb[0], sb[3]), (sb[1], sb[4]), (sb[2], sb[5])

# ---- sleeve on the bar's end, bolted through the bar's hole; boss for the adjusting screw (world at ON)
bar_dir = np.array([0.0, 0.0, 1.0])
SL_R = (21.0, 34.0)                                            # along the bar from the shaft
sleeve = box((SX - 5.0 - 2.0, SX + 5.0 + 2.0), (Y_FAR - 2.0, Y_NEAR + 2.0), (SHAFT[2] + SL_R[0], SHAFT[2] + SL_R[1]))
sleeve -= box((SX - 5.0 - 0.15, SX + 5.0 + 0.15), (Y_FAR - 0.15, Y_NEAR + 0.15), (SHAFT[2] + SL_R[0] - 1, SHAFT[2] + SL_R[1] + 1))
hole_c = np.array([SX, 0.0, SHAFT[2] + CRANK_HOLE_R])
sleeve -= cyl("y", hole_c, CLEAR25, (Y_FAR - 3.0, Y_NEAR + 3.0))                       # M2.5 x 10 through the bar's hole + nut
BOSS = ((TIP[0] + 5.5, 28.5), (Y_NEAR + 1.5, 4.0), (Z_BTN - 4.0, Z_BTN + 4.0))     # down past the bar: the jam nut sits below everything
sleeve += box(*BOSS)
sleeve -= cyl("x", (0, 0.0, Z_BTN), TAP, (BOSS[0][0] - 1.0, BOSS[0][1] + 1.0))         # headless M3 x 25 + jam nut below
sleeve_c = sleeve.transform(np.linalg.inv(crank_T(Q_ON))[:3, :4])                     # in the crank's solid frame


def sleeve_at(q):
    return sleeve_c.transform(crank_T(q)[:3, :4])


# ---- carrier
X_TOP = -r_out - 3.5
C_BOXES = {
    "base plate": ((X_TOP, S_X[1] + FIT + 2.0), (S_Y[0] - FIT - 2.0, 11.5), (0.0, 4.0)),
    "spine": ((X_TOP, -r_out + 1.5), (-3.0, 3.0), (0.0, Z_FRONT + LIP_T)),
    "cradle floor": ((S_X[1] + FIT, S_X[1] + FIT + 2.0), (S_Y[0] - FIT - 2.0, Y_FACE - 1.0), (0.0, S_Z[1])),
    "cradle top": ((S_X[0] - FIT - 2.0, S_X[0] - FIT), (S_Y[0] - FIT - 2.0, Y_FACE - 1.0), (0.0, S_Z[1])),
    "cradle outer wall": ((S_X[0] - FIT - 2.0, S_X[1] + FIT + 2.0), (S_Y[0] - FIT - 2.0, S_Y[0] - FIT), (0.0, S_Z[1])),
    "cradle rear wall": ((S_X[0] - FIT - 2.0, S_X[1] + FIT + 2.0), (S_Y[0] - FIT - 2.0, Y_FACE - 1.0), (0.0, S_Z[0] - FIT)),
}
carrier = Manifold()
for b in C_BOXES.values():
    carrier += box(*b)
for span in RINGS.values():
    carrier += cyl("z", (0.0, 0.0), r_out, span, SEG)
carrier -= cyl("z", (0.0, 0.0), r_in, (Z_TAIL - 1.0, Z_FRONT), SEG)
LOCK_Y = SIDE_OPEN * (r_in + 1.7)
for name, (a, b) in RINGS.items():
    carrier -= box((-r_in, r_in), sorted([0.0, SIDE_OPEN * (r_out + 6.0)]), (a - 0.5, b + 0.5))       # U, open on +y
    if name in LOCKED:
        carrier += box((-r_out, -r_in), sorted([0.0, SIDE_OPEN * (r_in + 4.6)]), (a, b))
        carrier += box((r_in, r_in + 4.6), sorted([0.0, SIDE_OPEN * (r_in + 4.6)]), (a, b))
        zc = (a + b) / 2
        carrier -= cyl("x", (0, LOCK_Y, zc), CLEAR, (-r_out - 1.0, r_in + 4.7))                         # M3 x 20 clearance
        carrier -= hexpocket("x", (0, LOCK_Y, zc), (r_in + 2.0, r_in + 4.7))                            # M3 nut from below
carrier -= box((-5.6, 5.6), (-r_out - 6.0, r_out + 6.0), (Z_FRONT - 0.5, Z_FRONT + LIP_T + 1.0))     # lip: top and bottom arcs only
zm = sum(RINGS["middle"]) / 2
carrier -= cyl("x", (0, 0, zm), TAP, (X_TOP - 1.0, -r_in + 1.0))                                       # M3 x 8 set screw, top
WRIST_HOLES = ((-3.0, -3.0), (-3.0, 3.0), (3.0, -3.0), (3.0, 3.0))                                      # PLACEHOLDER (measure)
for (x, y) in WRIST_HOLES:
    carrier -= cyl("z", (x, y, 0), 1.3, (-1.0, 5.0))
carrier -= box((S_X[0] - FIT, S_X[1] + FIT), (S_Y[0] - FIT, Y_FACE + 1.0), (S_Z[0] - FIT, S_Z[1] + 1.0))  # the servo's room (0.3 all round)
carrier -= cyl("y", SHAFT, HUB_R_TEETH + 1.5, (Y_FACE - 1.5, Y_NEAR + 5.0))                            # room for horn + hub
# cable windows (connector place unknown): outer wall and rear wall, frames kept
carrier -= box((S_X[0] + 5.0, S_X[1] - 5.0), (S_Y[0] - FIT - 3.0, S_Y[0] - FIT + 1.0), (S_Z[0] + 5.0, S_Z[1] - 5.0))
carrier -= box((S_X[0] + 5.0, S_X[1] - 5.0), (S_Y[0] + 4.0, Y_FACE - 5.0), (-1.0, S_Z[0] - FIT + 0.5))
# servo stop: an M3 x 10 screw through the outer wall just in front of the servo's front end
STOP_Z = S_Z[1] + FIT + 1.8
carrier += box((SX - 5.0, SX + 5.0), (S_Y[0] - FIT - 2.0, S_Y[0] - FIT), (S_Z[1], STOP_Z + 4.0))
carrier -= cyl("y", (SX, 0, STOP_Z), TAP, (S_Y[0] - FIT - 3.0, S_Y[0] + 6.0))

pointer = cyl("z", (0.0, 0.0), LASER_D / 2, (Z_TAIL, Z_FRONT), 48)
CLIP_BOX = ((-CLIP_W / 2, CLIP_W / 2), (LASER_D / 2 - 0.5, LASER_D / 2 + CLIP_H), (Z_TAIL, Z_FRONT - CLIP_FROM_FRONT))   # assumed on the open side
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


def ov(a, b):
    return round(float((a ^ b).volume()), 2)


R_TIP_REAL = float(np.linalg.norm(TIP - SHAFT))
Q_MAX = round(Q_ON + OVER / R_TIP_REAL, 3)
out = {"frame": "gripper_link, mm (+x = world down)", "shaft_mm": [round(float(v), 1) for v in SHAFT],
       "r_joint_rad": {"off (vendor default)": Q_OFF, "on": Q_ON, "never_above": Q_MAX, "never_below": Q_LO},
       "r_joint_pulses (500 = 0 rad; the turning sense is set when the crank is re-fitted)":
           {k: round(500 + v / RPT) for k, v in (("off", Q_OFF), ("on", Q_ON), ("max", Q_MAX), ("min", Q_LO))},
       "screw_tip_past_button_top_mm": {f"{q:.3f}": round(float(LASER_D / 2 + BTN_H - tip_at(q)[0]), 2) for q in (Q_LO, Q_OFF, Q_ON, Q_MAX)},
       "push_from_straight_up_deg": round(math.degrees(math.atan2(SX - TIP[0], SHAFT[2] - Z_BTN if False else Z_BTN - SHAFT[2])), 1),
       "travel_per_pulse_mm": round(R_TIP_REAL * RPT, 2)}
out["v6_carrier"] = write_stl(on_bed(carrier), HERE / "v6_carrier.stl", "ROSpider laser end effector v6 carrier, mm")
out["v6_sleeve"] = write_stl(on_bed(sleeve), HERE / "v6_sleeve.stl", "ROSpider laser end effector v6 sleeve, mm")
out["v6_assembly"] = write_stl(carrier + sleeve, HERE / "v6_assembly.stl", "ROSpider laser end effector v6 at ON, mm")

# ---- 1. the real crank and the sleeve over the range
qs = sorted(set(np.round(np.arange(Q_LO, Q_MAX + 1e-6, 0.05), 3).tolist() + [Q_OFF, Q_ON, Q_MAX]))
rng = {k: 0.0 for k in ("crank_vs_pointer", "crank_vs_carrier", "crank_vs_servo", "sleeve_vs_pointer", "sleeve_vs_carrier", "sleeve_vs_servo")}
for q in qs:
    c, s = moved_q(crank, q), sleeve_at(q)
    for k, v in (("crank_vs_pointer", ov(c, pointer)), ("crank_vs_carrier", ov(c, carrier)), ("crank_vs_servo", ov(c, servo)),
                 ("sleeve_vs_pointer", ov(s, pointer)), ("sleeve_vs_carrier", ov(s, carrier)), ("sleeve_vs_servo", ov(s, servo))):
        rng[k] = max(rng[k], v)
out["1_overlap_mm3_over_the_range_with_the_real_crank (0 = clear)"] = rng
out["1_hub_top_x (pointer bottom 6.5)"] = round(SX - HUB_R_SMOOTH, 1)

# ---- assembly (straight paths; overlap volumes, 0 = the step can be done)
asm = {}


def drv(axis, c, span, r=2.5):
    return cyl(axis, c, r, span)


asm["1_wrist_screws: driver from the front through the bores"] = max(ov(drv("z", (x, y, 0), (5.0, 150.0)), carrier) for x, y in WRIST_HOLES)
asm["2_servo_slides_in_from_the_front (-z), no crank yet"] = max(ov(servo.translate([0, 0, float(d)]), carrier) for d in np.arange(0, 61, 1.0))
asm["2_stop_screw: driver from -y outside"] = ov(drv("y", (SX, 0, STOP_Z), (-120.0, S_Y[0] - FIT - 2.1)), carrier)
crank_off = moved_q(crank, Q_OFF)
asm["3_crank_pushed_onto_the_horn (along -y)"] = max(ov(crank_off.translate([0, float(d), 0]), carrier + servo) for d in np.arange(0, 21, 1.0))
asm["3_horn_screw: driver from +y to the crank"] = ov(drv("y", SHAFT, (Y_NEAR + 0.2, 120.0)), carrier)
sl_path = [sleeve_c.transform((crank_T(Q_LO) @ np.array([[1, 0, 0, 0], [0, 1, 0, float(d)], [0, 0, 1, 0], [0, 0, 0, 1]]))[:3, :4])
           for d in np.arange(0, 21, 1.0)]       # along the bar (solid Y = own z), crank turned down to Q_LO
asm["4_sleeve_slides_onto_the_bar_end (crank at Q_LO)"] = max(ov(m, carrier + servo) for m in sl_path)
bolt_q = tf(hole_c[None, :], crank_T(Q_LO) @ np.linalg.inv(crank_T(Q_ON)))[0]
asm["4_sleeve_bolt: driver from +y at Q_LO"] = ov(drv("y", bolt_q, (Y_NEAR + 2.2, 120.0)), carrier)
asm["4_sleeve_nut on the servo side: room between the bar and the case face (mm)"] = round(Y_FAR - Y_FACE, 1)
stuff = carrier + servo + moved_q(crank, Q_OFF) + sleeve_at(Q_OFF) + horn
asm["5_pointer_slides_in_from_+y at OFF"] = max(ov(pointer.translate([0, float(d), 0]), stuff) for d in np.arange(0, 36, 1.0))
asm["5_lock_screws: driver from above"] = max(ov(drv("x", (0, LOCK_Y, sum(RINGS[n]) / 2), (-90.0, -r_out - 0.2)), carrier) for n in LOCKED)
asm["5_lock_nuts: from below into the hex pockets"] = max(ov(drv("x", (0, LOCK_Y, sum(RINGS[n]) / 2), (r_in + 4.8, 60.0), r=3.3), stuff) for n in LOCKED)
asm["6_adjusting_screw: 1.5 mm hex key from below at ON"] = ov(drv("x", (0, 0, Z_BTN), (BOSS[0][1] + 0.3, 80.0), r=1.0), carrier + servo + moved_q(crank, Q_ON))
asm["6_jam_nut (M3, 5.5 AF) below the boss: room at ON and OFF"] = max(ov(drv("x", (0, 0, Z_BTN), (BOSS[0][1] + 0.3, BOSS[0][1] + 3.0), r=3.3)
                                                                         .transform((crank_T(q) @ np.linalg.inv(crank_T(Q_ON)))[:3, :4]),
                                                                         carrier + servo + moved_q(crank, q)) for q in (Q_OFF, Q_ON, Q_MAX))
asm["6_sleeve_vs_its_own_crank_bar (should be 0: slot clearance)"] = ov(sleeve, crank)
out["assembly"] = asm

# ---- wrist roll vs the camera and link4
def T_arm(tip, q5=0.0):
    p, R = Arm(URDF, tip=tip).fk(np.array([0, 0, 0, 0, q5], float))
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p * 1000
    return M


solid = carrier + servo
roll = {}
for name in ("link4", "camera_connect_link", "depth_cam_link"):
    hits = []
    for q5 in np.round(np.arange(-2.09, 2.0901, 0.05), 2):
        Tl = np.linalg.inv(T_arm("gripper_link", q5)) @ T_arm(name, q5)
        P = tf((D["mesh_of"](name) * 1000.0).reshape(-1, 3), Tl)
        # coarse test: points inside the bounding boxes of the carrier pieces or the servo
        boxes = list(C_BOXES.values()) + [(S_X, S_Y, S_Z)]
        d = np.full(len(P), -1e9)
        for b in boxes:
            lo, hi = np.array([v[0] for v in b]), np.array([v[1] for v in b])
            d = np.maximum(d, np.minimum(P - lo, hi - P).min(1))
        if d.max() > -1.0:
            hits.append(float(q5))
    roll[name] = [min(hits), max(hits)] if hits else None
out["wrist_roll_joint5_rad_within_1mm_or_touching (URDF range +-2.09)"] = roll

# ---- mass, balance (as v4)
PLA = 1.24e-3


def centroid(m):
    t = tris_of(m)
    v6 = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    return (v6[:, None] * (t[:, 0] + t[:, 1] + t[:, 2])).sum(0) / (4.0 * v6.sum())


parts = {"carrier (solid PLA)": (carrier.volume() * PLA, centroid(carrier)), "sleeve (solid PLA)": (sleeve.volume() * PLA, centroid(sleeve)),
         "servo": (SERVO_M, np.array([SX, (S_Y[0] + S_Y[1]) / 2, (S_Z[0] + S_Z[1]) / 2])), "crank": (2.1, SHAFT + np.array([0, 0, 12.0])),
         "pointer": (30.0, np.array([0.0, 0.0, (Z_TAIL + Z_FRONT) / 2])), "screws, nuts": (5.0, np.array([8.0, 0.0, 40.0]))}
Mt = sum(m for m, _ in parts.values())
Ct = sum(m * c for m, c in parts.values()) / Mt
Tg = T_arm("gripper_link")
torq = {}
for jn, child in (("joint3", "link3"), ("joint4", "link4"), ("joint5", "link5")):
    j = [j for j in ET.parse(URDF).getroot().findall("joint") if j.get("name") == jn][0]
    a = np.array([float(x) for x in j.find("axis").get("xyz").split()])
    Tc = np.linalg.inv(Tg) @ T_arm(child)
    p, ax = Tc[:3, 3], Tc[:3, :3] @ a / np.linalg.norm(a)
    dd = Ct - p
    torq[jn] = round(Mt / 1000 * 9.81 * float(np.linalg.norm(dd - np.dot(dd, ax) * ax)) / 1000, 3)
out["mass_g"] = {k: round(v[0], 1) for k, v in parts.items()} | {"total": round(Mt, 1)}
out["com_mm"] = [round(float(v), 1) for v in Ct]
out["worst_gravity_torque_Nm (HX-12H 1.18)"] = torq

# ---- holes
out["holes"] = [
    {"hole": "wrist x4", "where": "base plate (+-3, +-3)", "size": "dia 2.6 x 4", "fastener": "PLACEHOLDER: the palm's own screws (measure)"},
    {"hole": "lock x2", "where": "rear and middle ring, across the +y mouth", "size": "3.4 clearance through the top arm; M3 hex pocket 2.7 deep in the bottom arm",
     "fastener": "M3 x 20 from above + M3 nut from below"},
    {"hole": "set screw", "where": "middle ring top", "size": "tap 2.8", "fastener": "M3 x 8 set screw"},
    {"hole": "servo stop", "where": "outer wall boss, just ahead of the servo", "size": "tap 2.8", "fastener": "M3 x 10 from outside (-y)"},
    {"hole": "sleeve bolt", "where": "through the crank bar's own hole (30 mm from the shaft)", "size": "2.8 clearance both walls",
     "fastener": "M2.5 x 10 + M2.5 nut on the servo side (room %.1f mm)" % (Y_FAR - Y_FACE)},
    {"hole": "adjusting", "where": "sleeve boss under the button", "size": "tap 2.8 x %.0f" % (BOSS[0][1] - BOSS[0][0]), "fastener": "M3 x 25 headless set screw + M3 jam nut below the boss"},
    {"hole": "cable windows", "where": "cradle outer wall and rear wall", "size": "about %.0f x %.0f mm" % (SERVO_W - 10, SERVO_L - 10), "fastener": "-"},
]
out["cable"] = {"exits": "front end of the cradle (open), windows in the outer and rear walls, the horn side (open)",
                "route": "along the base plate to the wrist, then to the joint5 servo (ID 23) on link4 with a slack loop for the roll range",
                "unknown": "the connector's place on the HX-12H and the old cable's length"}

# ---- camera (as v4 / v5)
import cv2  # noqa: E402
W, H, HFOV = 640, 400, 1.288
FPX = W / 2 / math.tan(HFOV / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2
C_G = np.linalg.inv(T_arm("depth_cam_frame")) @ Tg
C_G[:3, 3] /= 1000.0


def to_cam(tr):
    P = tr.reshape(-1, 3) / 1000.0
    return (P @ C_G[:3, :3].T + C_G[:3, 3]).reshape(-1, 3, 3)


def blocked(tr, target):
    Tc = to_cam(tr)
    d = (C_G[:3, :3] @ (np.asarray(target, float) / 1000.0)) + C_G[:3, 3]
    e1, e2 = Tc[:, 1] - Tc[:, 0], Tc[:, 2] - Tc[:, 0]
    h = np.cross(d, e2); a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = -Tc[:, 0]
    u = f * (s * h).sum(1)
    qv = np.cross(s, e1); v = f * (qv @ d)
    t = f * (e2 * qv).sum(1)
    return bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 0.999)).any())


def pix(p):
    p = (C_G[:3, :3] @ (np.asarray(p, float) / 1000.0)) + C_G[:3, 3]
    return [float(FPX * p[0] / p[2] + CX), float(FPX * p[1] / p[2] + CY)]


scene = np.concatenate([tris_of(m) for m in (carrier, sleeve, pointer, servo, horn, crank)])
mask = np.zeros((H, W), np.uint8)
Tc = to_cam(scene)
Tc = Tc[(Tc[:, :, 2] > 0.005).all(1)]
uv = np.stack([FPX * Tc[:, :, 0] / Tc[:, :, 2] + CX, FPX * Tc[:, :, 1] / Tc[:, :, 2] + CY], -1)
for t in np.round(uv).astype(np.int32):
    cv2.fillConvexPoly(mask, t, 1)
ex = Z_FRONT + LIP_T
out["camera"] = {"picture_hidden_pct": round(float(mask.mean() * 100), 1),
                 "spot_seen": {d: not blocked(scene, [0, 0, ex + d]) for d in (20, 30, 50, 80)},
                 "seam_+-60mm_seen_pct_at_50": round(100 * float(np.mean([(not blocked(scene, [0, y, ex + 50])) and 0 <= pix([0, y, ex + 50])[0] < W
                                                                            and 0 <= pix([0, y, ex + 50])[1] < H for y in np.arange(-60, 60.1, 2.0)])), 1)}
img = np.full((H, W, 3), 255, np.uint8); img[mask.astype(bool)] = (43, 121, 232)
for d in (20, 30, 50, 80):
    u = pix([0, 0, ex + d])
    cv2.circle(img, (int(u[0]), int(u[1])), 4, (40, 160, 40) if out["camera"]["spot_seen"][d] else (0, 0, 220), -1)
cv2.imwrite(str(HERE / "v6_camera.png"), img)
(HERE / "v6_parts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- preview: side view (real crank OFF/ON) + 3D
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

fig = plt.figure(figsize=(18, 7))
ax = fig.add_subplot(1, 2, 1)
for m, col, a in ((carrier, "#e8792b", 0.35), (servo, "#5b6470", 0.5), (pointer, "#f4e04d", 0.85), (moved_q(crank, Q_OFF), "#9ec5f0", 0.6),
                  (crank, "#2f6fb5", 0.8), (sleeve, "#1d9a4a", 0.9)):
    t = tris_of(m)
    ax.add_collection(PolyCollection(np.stack([t[:, :, 2], -t[:, :, 0]], -1), facecolors=col, edgecolors="none", alpha=a))
ax.set_xlim(-5, 110); ax.set_ylim(-45, 25); ax.set_aspect("equal"); ax.grid(alpha=0.3)
ax.set_xlabel("z forward [mm]"); ax.set_ylabel("up [mm]")
ax.set_title("side: real crank (light OFF, blue ON), teeth face down; sleeve (green) bolted through the bar's hole", fontsize=9)
ax3 = fig.add_subplot(1, 2, 2, projection="3d")
for m, col, a in ((servo, "#5b6470", 0.9), (crank, "#2f6fb5", 0.9), (pointer, "#f4e04d", 0.9), (carrier, "#e8792b", 0.95), (sleeve, "#1d9a4a", 0.95)):
    t = tris_of(m)
    ax3.add_collection3d(Poly3DCollection(np.stack([t[:, :, 2], t[:, :, 1], -t[:, :, 0]], -1), facecolor=col, edgecolor=(0, 0, 0, 0.1), linewidths=0.2, alpha=a))
ax3.set_xlim(-5, 110); ax3.set_ylim(-45, 25); ax3.set_zlim(-40, 25); ax3.set_box_aspect((115, 70, 65)); ax3.view_init(elev=18, azim=60)
ax3.set_xlabel("z forward"); ax3.set_ylabel("y"); ax3.set_zlabel("up")
ax3.set_title("from the front, pointer side (+y): U mouths, lock screws", fontsize=9)
fig.suptitle("Laser end effector v6 at ON", fontsize=12)
fig.savefig(HERE / "v6_preview.png", dpi=105, bbox_inches="tight", facecolor="white")
print("wrote", HERE / "v6_preview.png")
