#!/usr/bin/env python3
"""Laser end effector v7: the irc2026 end effector (body + U-shaped jaw + clamp bracket) rebuilt for ROSpider.

User's direction (12/03, option B): take the irc2026 final simple end effector, turn it over so the
jaw closes from BELOW and presses the button, keep the laser clamp that sticks out horizontally as it
is, and let the unit go straight out from the wrist. Parts:

  1. body    a closed box bolted to the wrist's horn disc (3 x M2 on the 14 mm circle, centring lip
             around the disc). The HX-12H servo sits inside, under the pointer, shaft sideways (y).
  2. cover   the box's +y wall, with the hole for the horn. 4 x M3 self-tapping screws.
  3. jaw     U-shaped, as irc 02_jaw, in two printed parts. Arm A + cross bar: arm A sits over the
             vendor crank (the crank lies in a pocket of its own outline; the crank's bar points
             forward at ON so its tip passes under the cross bar). Arm B: a separate arm screwed
             to the bar's -y end (2 x M3), turning on a bush screwed into the body's -y wall.
             (One rigid U cannot go on: arm A's pocket goes on along -y, arm B's pivot along +y.)
             The cross bar runs under the pointer and carries the press screw (M3 button head,
             dome up) in a slot, so the press point can be set anywhere 43-50 mm from the front.
  4. bush    pivot bush for arm B (5.0 x 5.4).
  5. bracket the irc2026 03_bracket_v6 clamp, cut from its STL UNCHANGED (split ring, two M3 ear
             screws, front stop lip with the beam hole), on a new spine and flange that bolt to
             the body's back plate with 2 x M3 into heat-set inserts. The pointer goes into the
             bracket on the bench; the bracket comes off for charging (2 screws).

Frame: gripper_link, mm: z = tool axis forward, +x = world DOWN in the walking pose (camera above at
x -40.6), y sideways. Nothing is measured, printed or fitted. Unknowns are listed in v7_parts.json.

  v7_body.stl, v7_cover.stl, v7_jaw.stl, v7_arm_b.stl, v7_bush.stl, v7_bracket.stl, v7_assembly.stl,
  v7_preview.png, v7_exploded.png, v7_camera.png, v7_parts.json
  irc_clamp_ring.stl  (the part cut from irc2026 03_bracket_v6_print.stl, kept so this runs without the archive)

Run (Isaac container):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v7/make_laser_v7.py'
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
from manifold3d import CrossSection, FillRule, Manifold, Mesh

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
IRC_BRACKET = ROOT / "local/archive/irc2026/hardware/end_effector/03_bracket_v6_print.stl"
RING_STL = HERE.parent / "common" / "irc_clamp_ring.stl"

# ---- pointer (POINTER_KEEPOUT.md, nominal; button 43-50 mm from the front, photo + irc drawing)
LASER_D, LASER_L, BTN_H = 13.0, 90.0, 0.5
BTN_RANGE = (43.0, 50.0)
BTN_NOM = 46.5
CLIP_FROM_FRONT, CLIP_W, CLIP_H = 45.0, 6.0, 3.5
# ---- servo HX-12H (hardware.yaml) and the real crank (vendor mesh)
SERVO_L, SERVO_W, SERVO_T, SERVO_M = 35.2, 31.0, 26.2, 36.3
SHAFT_FROM_END = 16.6               # shaft from the case's nearer end (vendor mesh: 16.6 / 18.6)
HUB_R_TEETH = 15.3
HORN_R, HORN_GAP = 10.0, 5.5        # horn disc; case face to the crank's near face
FIT = 0.3
# ---- wrist: link5's horn disc (vendor mesh, NOT measured): dia 19, 4 holes on a 14 mm circle at 0/90/180/270 deg
HORN5_R, HORN5_PCD_R = 9.5, 7.0
WRIST_SCREWS = ((-7.0, 0.0), (0.0, 7.0), (0.0, -7.0))       # the 4th hole (+7, 0) is under the top wall: no driver path
# ---- layout
Z_TAIL = 10.0
Z_FRONT = Z_TAIL + LASER_L
Z_BTN = Z_FRONT - BTN_NOM
Z_SLOT = (Z_FRONT - BTN_RANGE[1], Z_FRONT - BTN_RANGE[0])
YC = -3.0                            # servo centre (y)
S_X = (9.8, 9.8 + SERVO_W)
S_Y = (YC - SERVO_T / 2, YC + SERVO_T / 2)
S_Z = (4.3, 4.3 + SERVO_L)
SHAFT = np.array([(S_X[0] + S_X[1]) / 2, S_Y[1], S_Z[0] + SHAFT_FROM_END])
Y_FAR, Y_NEAR = S_Y[1] + HORN_GAP, S_Y[1] + HORN_GAP + 3.0     # crank faces: servo side, outer side
# body walls
BP = 4.0                             # back plate (servo region)
BP_UP = 6.5                          # back plate above the top wall (inserts, wrist screw counterbores)
X_TOPW = (7.3, S_X[0] - FIT)         # top wall, 0.8 under the pointer
X_BOT = (S_X[1] + FIT, S_X[1] + FIT + 2.5)
Y_WALL = (S_Y[0] - FIT - 4.0, S_Y[0] - FIT)     # -y wall, 4 thick: heat-set insert for the pivot
Y_COV = (S_Y[1] + FIT, S_Y[1] + FIT + 2.5)      # cover
Z_FW = (S_Z[1] + FIT, S_Z[1] + FIT + 2.5)       # front wall
X_UP = -22.0                         # top of the back plate (bracket flange)
# jaw
SHIFT = 3.8                          # the jaw goes on 3.8 mm to +y, then moves -y so arm A's pocket takes the crank
A_Y = (Y_FAR - 0.2, Y_NEAR + 0.2 + 4.0)          # arm A: pocket rim + 4 mm plate
POCKET_Y = (Y_FAR - 0.2 - 1.0, Y_NEAR + 0.2)
B_Y = (Y_WALL[0] - 0.2 - 5.0, Y_WALL[0] - 0.2)   # arm B: 5 thick, a separate part, 0.2 off the -y wall
BAR_X_TOP = 12.0                     # cross bar top at ON
BAR_T = 6.0
BAR_Z = (Z_SLOT[0] - 1.7 - 2.5, Z_SLOT[1] + 1.7 + 2.5)
# press screw: M3 x 12 button head, dome up; nut above the bar sets the height, nut below locks
HEAD_D, HEAD_H, NUT_AF, NUT_H = 5.7, 1.65, 5.5, 2.4
PRESS = 0.8
TIP = np.array([LASER_D / 2 + BTN_H - PRESS, 0.0, Z_BTN])
Q_OFF, Q_ON, Q_LO = 0.0, 0.19, -0.30
OVER = 0.7
RPT = math.radians(240.0) / 1000
SEG = 96


def box(x, y, z):
    return Manifold.cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]).translate([x[0], y[0], z[0]])


def cyl(axis, c, r, span, seg=48):
    m = Manifold.cylinder(span[1] - span[0], r, r, seg)
    if axis == "x":
        return m.rotate([0.0, 90.0, 0.0]).translate([span[0], c[1], c[2]])
    if axis == "y":
        return m.rotate([-90.0, 0.0, 0.0]).translate([c[0], span[0], c[2]])
    return m.translate([c[0], c[1], span[0]])


def hexprism(axis, c, span, af):
    return cyl(axis, c, af / math.sqrt(3), span, 6)


def roty(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4); T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return T


def tf(P, T):
    return P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def load_stl(p):
    b = open(p, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    if len(b) != 84 + 50 * n:                      # ASCII
        V = [list(map(float, l.split()[1:4])) for l in b.decode().splitlines() if l.strip().startswith("vertex")]
        V = np.asarray(V, np.float64)
    else:
        a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        V = a["v"].reshape(-1, 3).astype(np.float64)
    u, inv = np.unique(np.round(V, 4), axis=0, return_inverse=True)
    return Manifold(Mesh(vert_properties=u.astype(np.float32), tri_verts=inv.reshape(-1, 3).astype(np.uint32)))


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


def tris_of(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]


def ov(a, b):
    return round(float((a ^ b).volume()), 2)


# ======================================================================= 5. the irc clamp (unchanged)
# irc bracket frame: ring axis z, centre (21.15, -0.8); the pointer's front face rests on the lip's inner
# face at z 32.4 (lip 32.4-34.0, beam hole); split toward +x, ear screws along y at z 4 and 16.
RING_C, LIP_IN = (21.15, -0.8), 32.4
if IRC_BRACKET.exists():
    br = load_stl(IRC_BRACKET)
    keep = cyl("z", RING_C, 10.25, (-1.6, 34.5), SEG) + box((RING_C[0], 42.0), (-9.0, 7.0), (-1.6, 21.6))
    ring_irc = br ^ keep
    ring_irc = max(ring_irc.decompose(), key=lambda m: m.volume())      # drop slivers of the old plate
    write_stl(ring_irc, RING_STL, "irc2026 03_bracket_v6 clamp ring (cut, unchanged), irc bracket frame, mm")
ring_irc = load_stl(RING_STL)
ring = ring_irc.translate([-RING_C[0], -RING_C[1], Z_FRONT - LIP_IN])    # ears point down (+x), as the jaw
rb = ring.bounding_box()
RING_Z = (rb[2], rb[5])

# ======================================================================= servo, crank
servo = box(S_X, S_Y, S_Z)
horn = cyl("y", SHAFT, HORN_R, (S_Y[1], Y_FAR))

T_own = D["mesh_of"]("r_link") * 1000.0
polys = []
for t in T_own[:, :, [1, 2]]:
    a = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])
    if abs(a) > 1e-6:
        polys.append(t.tolist() if a > 0 else t[::-1].tolist())
crank_xs = CrossSection(polys, FillRule.Positive)            # (own y, own z), the shaft at the origin
crank_solid = crank_xs.extrude(3.0)                          # solid (X, Y, Z) = (own y, own z, own x)
# the crank's bar points straight forward at ON (teeth down): its tip then passes under the cross bar, so the
# jaw can slide onto it along -y (pointing it at the press point buries the tip in the bar: no way on)
th = 0.0
OWN_ON = np.eye(4)
OWN_ON[:3, 0], OWN_ON[:3, 1], OWN_ON[:3, 2] = [1, 0, 0], [0, 0, 1], [0, -1, 0]
OWN_ON = roty(th) @ OWN_ON
OWN_ON[:3, 3] = [SHAFT[0], Y_NEAR, SHAFT[2]]
SENSE = 1.0


def jaw_T(q):
    """rigid motion of the jaw (and crank) from ON to servo angle q: rotation about the shaft (y)."""
    Tq = np.eye(4); Tq[:3, 3] = SHAFT
    Ti = np.eye(4); Ti[:3, 3] = -SHAFT
    return Tq @ roty(SENSE * (q - Q_ON)) @ Ti


def at(m, q):
    return m.transform(jaw_T(q)[:3, :4])


if tf(TIP[None, :], jaw_T(Q_ON + 0.01))[0][0] > TIP[0]:      # q up must lift the press point (-x)
    SENSE = -1.0
crank = crank_solid.transform(OWN_ON[:3, :4])               # world, at ON
pocket = crank_xs.offset(0.2)
pocket = pocket.extrude(POCKET_Y[1] - POCKET_Y[0]).translate([0, 0, -(POCKET_Y[1] - Y_NEAR)])  # own x reversed: Z=0 at Y_NEAR
pocket = pocket.transform(OWN_ON[:3, :4])

# ======================================================================= 1. body
body = Manifold()
B_BOXES = {
    "back plate": ((-11.5, X_BOT[1]), (Y_WALL[0], Y_COV[0]), (0.0, BP)),
    "back plate, upper (inserts)": ((X_UP, X_TOPW[0] + 0.01), (-12.0, Y_COV[0]), (0.0, BP_UP)),
    "top wall": (X_TOPW, (Y_WALL[0], Y_COV[0]), (0.0, Z_FW[1])),
    "bottom wall": (X_BOT, (Y_WALL[0], Y_COV[0]), (0.0, Z_FW[1])),
    "-y wall": ((X_TOPW[0], X_BOT[1]), Y_WALL, (0.0, Z_FW[1])),
    "front wall": ((X_TOPW[0], X_BOT[1]), (Y_WALL[0], Y_COV[0]), Z_FW),
}
for b in B_BOXES.values():
    body += box(*b)
# cover screw bosses at the +y edge: two beside the pointer above the top wall, two under the bottom wall
CS_TOP_X, CS_BOT_X = 6.65, X_BOT[1] + 1.5
COVER_SCREWS = [(CS_TOP_X, 7.0), (CS_TOP_X, Z_FW[1] - 3.6), (CS_BOT_X, 7.0), (CS_BOT_X, Z_FW[1] - 3.6)]
for (x, z) in COVER_SCREWS:
    if x < 10:
        body += box((3.8, X_TOPW[1]), (6.0, Y_COV[0]), (z - 3.3, z + 3.3))
    else:
        body += box((X_BOT[0], X_BOT[1] + 3.0), (Y_COV[0] - 6.0, Y_COV[0]), (z - 3.3, z + 3.3))
# centring lip around link5's horn disc
body += cyl("z", (0, 0), HORN5_R + 2.0, (-1.5, 0.01), SEG) - cyl("z", (0, 0), HORN5_R + 0.25, (-2.0, 0.5), SEG)
# holes
body -= box((S_X[0] - FIT, S_X[1] + FIT), (S_Y[0] - FIT, Y_COV[0] + 1.0), (S_Z[0] - FIT, S_Z[1] + FIT))   # servo room, open to +y
for (x, y) in WRIST_SCREWS:
    body -= cyl("z", (x, y), 1.2, (-2.0, BP_UP + 1.0))                     # M2 clearance 2.4
    body -= cyl("z", (x, y), 2.2, (2.5, BP_UP + 1.0))                      # head counterbore dia 4.4 from 2.5
body -= cyl("z", (0, 0), 3.5, (-2.0, BP_UP + 1.0))                         # link5 horn's own centre screw head
BR_SCREWS = ((-16.0, -8.0), (-16.0, 8.0))
for (x, y) in BR_SCREWS:
    body -= cyl("z", (x, y), 2.0, (BP_UP - 5.0, BP_UP + 1.0))               # M3 heat-set insert, dia 4.0 x 5
for (x, z) in COVER_SCREWS:
    body -= cyl("y", (x, 0, z), 1.25, (Y_COV[0] - 5.5, Y_COV[0] + 1.0))      # M3 self-tapping pilot 2.5 x 5.5
PIVOT_INSERT = (Y_WALL[0] - 1.0, Y_WALL[0] + 3.5)
body -= cyl("y", SHAFT, 2.0, PIVOT_INSERT)                                  # M3 heat-set insert in the -y wall
# cable windows (the HX-12H connector's place is not known): bottom wall rear, -y wall rear-low
WIN_BOT = ((X_BOT[0] - 1, X_BOT[1] + 1), (S_Y[0] + 3.0, S_Y[0] + 17.0), (S_Z[0] + 1.5, S_Z[0] + 11.5))
WIN_SIDE = ((S_X[1] - 10.0, S_X[1] - 2.0), (Y_WALL[0] - 1, Y_WALL[1] + 1), (S_Z[0] + 0.5, S_Z[0] + 7.5))
body -= box(*WIN_BOT)
body -= box(*WIN_SIDE)

# ======================================================================= 2. cover
cover = box((X_TOPW[0], X_BOT[1]), Y_COV, (0.0, Z_FW[1]))
for (x, z) in COVER_SCREWS:
    if x < 10:
        cover += box((3.8, X_TOPW[0] + 0.01), Y_COV, (z - 3.3, z + 3.3))
    else:
        cover += box((X_BOT[1] - 0.01, X_BOT[1] + 3.0), Y_COV, (z - 3.3, z + 3.3))
    cover -= cyl("y", (x, 0, z), 1.7, (Y_COV[0] - 1, Y_COV[1] + 1))
cover -= cyl("y", SHAFT, HORN_R + 0.6, (Y_COV[0] - 1, Y_COV[1] + 1))

# ======================================================================= 3. jaw (built at ON)
bar = box((BAR_X_TOP, BAR_X_TOP + BAR_T), (B_Y[1], A_Y[1]), BAR_Z)
bar -= box((BAR_X_TOP - 1, BAR_X_TOP + BAR_T + 1), (-1.7, 1.7), (Z_SLOT[0], Z_SLOT[1])) \
    + cyl("x", (0, 0, Z_SLOT[0]), 1.7, (BAR_X_TOP - 1, BAR_X_TOP + BAR_T + 1)) + cyl("x", (0, 0, Z_SLOT[1]), 1.7, (BAR_X_TOP - 1, BAR_X_TOP + BAR_T + 1))
# arm A: plate over the crank (its outline + 2.5) joined to the bar's end, pocket of the crank's outline
rim = crank_xs.offset(2.5).extrude(A_Y[1] - A_Y[0])
rim = rim.translate([0, 0, -(A_Y[1] - Y_NEAR)]).transform(OWN_ON[:3, :4])
bar_end_A = box((BAR_X_TOP, BAR_X_TOP + BAR_T), A_Y, BAR_Z)
HOLE30 = tf(np.array([[0.0, 30.0, 0.0]]), OWN_ON)[0]                    # the crank's own hole, 30 mm along the bar
link_A = Manifold.batch_hull([cyl("y", HOLE30, 6.5, A_Y), bar_end_A])
arm_A = rim + link_A
arm_A -= pocket
arm_A -= cyl("y", SHAFT, 3.4, (A_Y[0] - 1, A_Y[1] + 1))                    # horn screw: head and driver
# arm B (separate part): hub round the pivot joined to the bar's -y end face by 2 x M3 x 10 self-tapping
B_SCREWS = ((BAR_X_TOP + BAR_T / 2, BAR_Z[0] + 3.5), (BAR_X_TOP + BAR_T / 2, BAR_Z[1] - 3.5))
hub_B = cyl("y", SHAFT, 8.0, B_Y)
arm_B = Manifold.batch_hull([hub_B, box((BAR_X_TOP, BAR_X_TOP + BAR_T), B_Y, BAR_Z)])
arm_B -= cyl("y", SHAFT, 2.7, (B_Y[0] - 1, B_Y[1] + 1))                   # rides on the bush (dia 5.0 + 0.4)
for (x, z) in B_SCREWS:
    arm_B -= cyl("y", (x, 0, z), 1.7, (B_Y[0] - 1, B_Y[1] + 1))
    bar -= cyl("y", (x, 0, z), 1.25, (B_Y[1] - 0.5, B_Y[1] + 8.0))        # pilot 2.5 x 8 in the bar end
jaw = arm_A + bar
jaw -= pocket                                                               # the crank's tip also sits in the bar
# keep the jaw off the cover screw heads and the body: nothing inside the body's y range except the bar
# ======================================================================= 4. pivot bush
bush = cyl("y", SHAFT, 2.5, (B_Y[0] - 0.2, Y_WALL[0]))                   # clamped to the wall by the screw; B turns on it
bush -= cyl("y", SHAFT, 1.7, (B_Y[0] - 2, Y_WALL[0] + 1))

# press screw (M3 x 12 button head, dome up) with the height nut above the bar and the lock nut below, at ON
def press_parts(zs):
    x0 = TIP[0]
    head = cyl("x", (0, 0, zs), HEAD_D / 2, (x0, x0 + HEAD_H))
    shank = cyl("x", (0, 0, zs), 1.5, (x0 + HEAD_H, x0 + HEAD_H + 12.0))
    nut_up = hexprism("x", (0, 0, zs), (BAR_X_TOP - NUT_H, BAR_X_TOP), NUT_AF)
    nut_lo = hexprism("x", (0, 0, zs), (BAR_X_TOP + BAR_T, BAR_X_TOP + BAR_T + NUT_H), NUT_AF)
    return head + shank, nut_up + nut_lo


screw_nom, nuts_nom = press_parts(Z_BTN)
press = screw_nom + nuts_nom

# ======================================================================= 5. bracket = irc ring + spine + flange
SPINE_X = (-17.0, -7.4)
spine = box(SPINE_X, (-4.5, 4.5), (BP_UP, 80.0))
spine += (box(SPINE_X, (-4.5, 4.5), (79.0, 80.0)) + box((-10.6, -7.4), (-4.5, 4.5), (91.0, 92.0))).hull()
flange = box((X_UP, SPINE_X[1]), (-12.0, 12.0), (BP_UP, BP_UP + 6.0))
for (x, y) in BR_SCREWS:
    flange -= cyl("z", (x, y), 1.7, (BP_UP - 1, BP_UP + 7))
bracket = ring + spine + flange                                          # spine stays above x -7.4: the irc bore (r 7.2) is not touched

# ======================================================================= pointer (nominal) with clip and button
pointer = cyl("z", (0.0, 0.0), LASER_D / 2, (Z_TAIL, Z_FRONT), 48)
btn = cyl("x", (0, 0, Z_BTN), 2.0, (LASER_D / 2 - 0.5, LASER_D / 2 + BTN_H))
CLIP = {s: box((-CLIP_W / 2, CLIP_W / 2), sorted([s * (LASER_D / 2 - 0.5), s * (LASER_D / 2 + CLIP_H)]), (Z_TAIL, Z_FRONT - CLIP_FROM_FRONT)) for s in (+1, -1)}
pointer_p = pointer + CLIP[+1]           # the clip side is not known: both sides are checked
pointer_m = pointer + CLIP[-1]

# ======================================================================= checks
out = {"frame": "gripper_link, mm (+x = world down)", "shaft_mm": [round(float(v), 1) for v in SHAFT]}
R_TIP = float(np.linalg.norm((TIP - SHAFT) * [1, 0, 1]))
Q_MAX = round(Q_ON + OVER / R_TIP, 3)
out["press"] = {
    "radius_shaft_to_press_point_mm": round(R_TIP, 1),
    "push_direction_from_straight_up_deg": round(math.degrees(math.atan2(SHAFT[0] - TIP[0], TIP[2] - SHAFT[2])), 1),
    "press_point_slot_from_front_mm": list(BTN_RANGE),
    "head_top_past_button_top_mm (+ = pressing)": {f"{q:.3f}": round(float(LASER_D / 2 + BTN_H - tf(TIP[None, :], jaw_T(q))[0][0]), 2)
                                                  for q in (Q_LO, Q_OFF, Q_ON, Q_MAX)},
    "travel_per_pulse_mm": round(R_TIP * RPT, 2),
    "force_at_the_button_if_the_servo_stalls_N (1.18 N.m)": round(1.18 / (R_TIP / 1000), 1),
}
out["r_joint_rad"] = {"off (vendor default 500)": Q_OFF, "on": Q_ON, "never_above": Q_MAX, "lowest_checked": Q_LO}
out["r_joint_pulses (500 = 0 rad; the turning sense is set when the crank is fitted)"] = \
    {k: round(500 + v / RPT) for k, v in (("off", Q_OFF), ("on", Q_ON), ("max", Q_MAX), ("lowest", Q_LO))}

files = {}
files["v7_body"] = write_stl(body, HERE / "v7_body.stl", "ROSpider laser EE v7 body, gripper_link frame, mm")
files["v7_cover"] = write_stl(cover, HERE / "v7_cover.stl", "ROSpider laser EE v7 cover, gripper_link frame, mm")
files["v7_jaw"] = write_stl(at(jaw, Q_OFF), HERE / "v7_jaw.stl", "ROSpider laser EE v7 jaw at OFF, gripper_link frame, mm")
files["v7_arm_b"] = write_stl(at(arm_B, Q_OFF), HERE / "v7_arm_b.stl", "ROSpider laser EE v7 jaw arm B at OFF, gripper_link frame, mm")
files["v7_bush"] = write_stl(bush, HERE / "v7_bush.stl", "ROSpider laser EE v7 pivot bush, mm")
files["v7_bracket"] = write_stl(bracket, HERE / "v7_bracket.stl", "ROSpider laser EE v7 bracket (irc clamp ring + spine), mm")
files["v7_assembly"] = write_stl(body + cover + at(jaw, Q_ON) + at(arm_B, Q_ON) + bush + bracket, HERE / "v7_assembly.stl", "ROSpider laser EE v7 at ON, mm")
files["irc_clamp_ring"] = {"file": RING_STL.name, "volume_cm3": round(ring.volume() / 1000, 2), "from": "irc2026 hardware/end_effector/03_bracket_v6_print.stl, cut, not changed"}
out["files (gripper_link frame; turn them onto a flat face in the slicer)"] = files

# 1. moving parts over the range
qs = sorted(set(np.round(np.arange(Q_LO, Q_MAX + 1e-6, 0.02), 3).tolist() + [Q_OFF, Q_ON, Q_MAX]))
static = {"body": body, "cover": cover, "bush": bush, "bracket": bracket, "servo": servo, "horn": horn}
rng = {}
for q in qs:
    for mname, m in (("jaw (arm A + bar)", at(jaw, q)), ("arm B", at(arm_B, q)), ("crank", at(crank, q)), ("press screw+nuts", at(press, q))):
        for sname, s in list(static.items()) + [("pointer (clip +y)", pointer_p), ("pointer (clip -y)", pointer_m)]:
            if mname == "crank" and sname == "horn":
                continue
            v = ov(m, s)
            if mname == "press screw+nuts" and sname.startswith("pointer"):
                continue                       # pressing the button is checked below
            k = f"{mname} vs {sname}"
            rng[k] = max(rng.get(k, 0.0), v)
    if q <= Q_OFF:
        rng["press head vs pointer below OFF (must be 0)"] = max(rng.get("press head vs pointer below OFF (must be 0)", 0.0), ov(at(screw_nom, q), pointer))
out["1_overlap_mm3_over_the_range Q_LO..Q_MAX (0 = clear)"] = {k: v for k, v in sorted(rng.items())}
out["1_crank_in_its_pocket (0 = the pocket fits round the real crank)"] = ov(crank, jaw)
out["1_arm_B_vs_bar (faces touch, 0)"] = ov(arm_B, jaw)
# press point over the slot: the head must reach the button wherever it sits in 43-50
reach = {}
for btn_ff in BTN_RANGE + (BTN_NOM,):
    zs = Z_FRONT - btn_ff
    reach[f"{btn_ff:.1f} mm from the front"] = "slot reaches" if Z_SLOT[0] - 1e-6 <= zs <= Z_SLOT[1] + 1e-6 else "OUT OF THE SLOT"
out["1_press_slot"] = reach
static_all = body + cover + bush + bracket + servo
out["1_fixed_parts_overlap_mm3 (0 = clear)"] = {
    "body vs cover": ov(body, cover), "body vs servo": ov(body, servo), "cover vs servo": ov(cover, servo),
    "cover vs horn": ov(cover, horn), "body vs bracket": ov(body, bracket), "bush vs body": ov(bush, body),
    "bracket vs pointer (clip +y / -y)": [ov(bracket, pointer_p), ov(bracket, pointer_m)],
    "body+cover vs pointer (clip +y / -y)": [ov(body + cover, pointer_p), ov(body + cover, pointer_m)],
}
out["1_gaps_mm"] = {"pointer bottom to top wall": round(X_TOPW[0] - LASER_D / 2, 2), "pointer top to spine": round(-LASER_D / 2 - SPINE_X[1], 2),
                    "cover to arm A rim": round(A_Y[0] - Y_COV[1], 2), "crank to cover": round(Y_FAR - Y_COV[1], 2),
                    "arm B to -y wall (bush collar)": round(Y_WALL[0] - B_Y[1], 2), "pointer in the irc bore (per side)": round(7.2 - LASER_D / 2, 2)}

# 2. assembly, step by step (straight paths, overlap volumes; 0 = the step can be done)
asm = {}


def drv(axis, c, span, r=2.5):
    return cyl(axis, c, r, span)


def path(m, vec, steps, others):
    vec = np.asarray(vec, float)
    return max(ov(m.translate((vec * s).tolist()), others) for s in np.linspace(0, 1, steps))


wrist_tools = max(ov(drv("z", (x, y, 0), (2.6, 160.0), r=2.2), body) for x, y in WRIST_SCREWS)
asm["1 body onto the wrist disc; 3 x M2 x 6: hex key from the front"] = wrist_tools
asm["2 servo into the body from +y (cover off)"] = path(servo, (0, 40, 0), 41, body)
asm["3 cover onto the horn along -y"] = path(cover, (0, 40, 0), 41, body + servo + horn)
asm["3 cover screws: driver from +y"] = max(ov(drv("y", (x, 0, z), (Y_COV[1] + 2.0, 150.0)), body + cover) for x, z in COVER_SCREWS)
crank_off = at(crank, Q_OFF)
asm["4 crank onto the spline along -y (horn screw from +y)"] = path(crank_off, (0, 40, 0), 41, body + cover + servo + horn)
asm["4 horn screw: driver from +y"] = ov(drv("y", SHAFT, (Y_NEAR + 0.2, 150.0), r=2.0), body + cover)
jaw_off = at(jaw, Q_OFF)
B_off = at(arm_B, Q_OFF)
stuff4 = body + cover + servo + horn + crank_off
asm["5a jaw on from the front: 3.8 mm to +y, slid back along -z"] = path(jaw_off.translate([0, SHIFT, 0]), (0, 0, 80), 81, stuff4)
asm["5b jaw moved -y 3.8 mm: arm A's pocket takes the crank"] = path(jaw_off, (0, SHIFT, 0), 20, stuff4)
asm["5c arm B with the bush on, along +y from 40 mm out"] = path(B_off + bush, (0, -40, 0), 41, body + jaw_off + servo)
asm["5c pivot screw M3 x 12 + washer: driver from -y"] = ov(drv("y", SHAFT, (-150.0, B_Y[0] - 0.3)), body + jaw_off + B_off)
asm["5c arm B to bar, 2 x M3 x 10: driver from -y"] = max(ov(drv("y", tf(np.array([[x, 0.0, z]]), jaw_T(Q_OFF))[0], (-150.0, B_Y[0] - 0.3)), body + jaw_off + B_off)
                                                      for x, z in B_SCREWS)
press_off = at(press, Q_OFF)
asm["6 press screw + nuts (pointer not in yet): hand/driver room above the slot at OFF"] = ov(at(drv("x", (0, 0, Z_BTN), (-60.0, TIP[0] - 0.1), r=3.0), Q_OFF), body + cover + jaw_off + B_off)
asm["6 lock nut below the bar: wrench room at OFF"] = ov(at(drv("x", (0, 0, Z_BTN), (BAR_X_TOP + BAR_T + 0.1, 80.0), r=5.0), Q_OFF), body + cover + jaw_off + servo)
bench = bracket
asm["7 pointer into the bracket on the bench: from behind, along +z (clip +y / -y)"] = [
    path(p.translate([0, 0, -(RING_Z[0] - Z_TAIL) - 2 * LASER_L]), (0, 0, (RING_Z[0] - Z_TAIL) + 2 * LASER_L), 140, bench) for p in (pointer_p, pointer_m)]
loaded = bracket + pointer_p
stuff6 = body + cover + servo + horn + crank_off + jaw_off + B_off + bush + press_off
asm["8 bracket with the pointer onto the back plate: along -z from 60 mm ahead (jaw at OFF)"] = path(loaded.translate([0, 0, 60]), (0, 0, -60), 121, stuff6)
asm["8 bracket screws (M3 x 10 into inserts): driver from the front"] = max(ov(drv("z", (x, y, 0), (BP_UP + 6.2, 200.0)), bracket + stuff6) for x, y in BR_SCREWS)
asm["8 clip side +y / -y: bracket path with the other clip"] = path((bracket + pointer_m).translate([0, 0, 60]), (0, 0, -60), 121, stuff6)
asm["9 charging = steps 8 backwards (2 screws, bracket + pointer forward)"] = "same path as 8"
out["2_assembly_overlap_mm3 (0 = the step can be done)"] = asm
# ring ear screws: from the irc STL the holes run along y at irc z 4 and 16 -> here z = Z_FRONT - LIP_IN + 4 / + 16, x = ear
ear_z = [Z_FRONT - LIP_IN + 4.0, Z_FRONT - LIP_IN + 16.0]
ear_free = []
for z in ear_z:
    for s in (+1, -1):
        ear_free.append(ov(drv("y", (16.0, 0, z), sorted([s * 12.0, s * 150.0])), stuff6 + jaw_off))
out["2_ring_ear_screw_drivers_clear (each side, 0 = clear)"] = ear_free

# 3. wrist roll: everything against link4 and the camera over joint5
def T_arm(tip, q5=0.0):
    p, R = Arm(URDF, tip=tip).fk(np.array([0, 0, 0, 0, q5], float))
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p * 1000
    return M


def link_solid(name):
    tri = D["mesh_of"](name) * 1000.0
    V = tri.reshape(-1, 3)
    u, inv = np.unique(np.round(V, 3), axis=0, return_inverse=True)
    m = Manifold(Mesh(vert_properties=u.astype(np.float32), tri_verts=inv.reshape(-1, 3).astype(np.uint32)))
    if m.status().name != "NoError" or m.volume() <= 0:
        return Manifold.hull_points(V.tolist()), "convex hull (mesh not closed)"
    return m, "mesh"


tool = body + cover + bush + bracket + servo + jaw_off + B_off + press_off + pointer_p
roll = {}
for name in ("link4", "camera_connect_link", "depth_cam_link"):        # link5 = the disc the body is bolted to
    sol, kind = link_solid(name)
    hits = []
    for q5 in np.round(np.arange(-2.09, 2.0901, 0.05), 2):
        Tl = np.linalg.inv(T_arm("gripper_link", q5)) @ T_arm(name, q5)
        if ov(sol.transform(Tl[:3, :4]), tool) > 0.5:
            hits.append(float(q5))
    roll[name] = {"model": kind, "joint5_rad_touching": hits}
out["3_wrist_roll_joint5 (URDF +-2.09 rad; overlap > 0.5 mm3 counts)"] = roll

# 4. mass and balance
PLA = 1.24e-3


def centroid(m):
    t = tris_of(m)
    v6 = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    return (v6[:, None] * (t[:, 0] + t[:, 1] + t[:, 2])).sum(0) / (4.0 * v6.sum())


parts = {"body": (body.volume() * PLA, centroid(body)), "cover": (cover.volume() * PLA, centroid(cover)),
         "jaw (arm A + bar)": (jaw.volume() * PLA, centroid(jaw_off)), "arm B": (arm_B.volume() * PLA, centroid(B_off)), "bush": (bush.volume() * PLA, centroid(bush)),
         "bracket": (bracket.volume() * PLA, centroid(bracket)),
         "servo": (SERVO_M, np.array([(S_X[0] + S_X[1]) / 2, (S_Y[0] + S_Y[1]) / 2, (S_Z[0] + S_Z[1]) / 2])),
         "crank": (2.1, SHAFT + np.array([0, 3, 0])), "pointer": (30.0, np.array([0.0, 0.0, (Z_TAIL + Z_FRONT) / 2])),
         "screws, nuts, inserts (about 14)": (8.0, np.array([10.0, 0.0, 30.0]))}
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
out["4_mass_g (printed parts as solid PLA)"] = {k: round(v[0], 1) for k, v in parts.items()} | {"total": round(Mt, 1)}
out["4_com_mm"] = [round(float(v), 1) for v in Ct]
out["4_worst_gravity_torque_Nm (HX-12H 1.18; arm servos as hardware.yaml)"] = torq
# rough strength: the press reaction at a servo stall goes pointer -> ring -> spine -> flange -> back plate
F = 1.18 / (R_TIP / 1000)
L_sp = (Z_BTN - (BP_UP + 6.0)) / 1000
b_, h_ = 9.0, SPINE_X[1] - SPINE_X[0]
out["4_spine_root_bending_at_a_stall_MPa (PLA ~50, layers ~20-30)"] = round(F * L_sp / (b_ * h_ ** 2 / 6) * 1000, 1)
out["4_bracket_screw_tension_at_a_stall_N_each (2 x M3 inserts, ~400 N pull-out)"] = round(F * (Z_BTN - BP_UP) / (abs(BR_SCREWS[0][0]) - abs(SPINE_X[1])) / 2, 0)

# 5. fasteners and holes
out["5_fasteners"] = [
    {"where": "body -> link5 horn disc", "what": "3 x M2 x 6 (into the disc's 14 mm circle holes; 4th hole unused)", "hole": "2.4 through 2.5 mm, counterbore 4.4 from the front",
     "access": "hex key from the front, before the bracket", "unknown": "screw size and thread of the disc holes (mesh: about 1.6 mm)"},
    {"where": "body centring lip", "what": "-", "hole": f"ring {2 * (HORN5_R + 0.25):.1f} inside, 1.5 deep, round the disc", "access": "-", "unknown": "the disc's real diameter (mesh 19.0)"},
    {"where": "cover -> body", "what": "4 x M3 x 10 self-tapping (or M3 x 10 + inserts)", "hole": "3.4 in the cover, pilot 2.5 x 5.5 in the bosses", "access": "driver from +y, before the jaw", "unknown": "-"},
    {"where": "crank -> servo horn", "what": "the vendor horn screw (as now)", "hole": "-", "access": "driver from +y through arm A's 6.8 hole", "unknown": "spline steps: the crank's angle on the spline"},
    {"where": "jaw arm B pivot", "what": "M3 x 12 + washer, printed bush 5.0 x 5.4 (B turns on it), M3 heat-set insert in the -y wall", "hole": "insert 4.0 x 4.5, arm B 5.4",
     "access": "driver from -y", "unknown": "-"},
    {"where": "arm B -> bar end", "what": "2 x M3 x 10 self-tapping", "hole": "3.4 in arm B, pilot 2.5 x 8 in the bar", "access": "driver from -y", "unknown": "-"},
    {"where": "press screw", "what": "M3 x 12 button head (dome up) + 2 M3 nuts: upper nut sets the height, lower nut locks", "hole": f"slot 3.4 wide in the cross bar, {BTN_RANGE[0]:.0f}-{BTN_RANGE[1]:.0f} mm from the pointer's front",
     "access": "fingers / 5.5 wrench at OFF, before the bracket", "unknown": "button position, height and travel"},
    {"where": "irc clamp ring", "what": "2 x M3 + nuts in the irc ears (unchanged)", "hole": "irc", "access": "driver along y from either side", "unknown": "-"},
    {"where": "bracket -> body back plate", "what": "2 x M3 x 10 into M3 heat-set inserts (4.0 x 5)", "hole": "3.4 in the flange", "access": "driver from the front beside the spine", "unknown": "-"},
]
out["5_cable"] = {"exits": "windows in the bottom wall and the -y wall at the rear (connector place unknown)",
                  "route": "down the back plate to the wrist, then to the joint5 servo (ID 23) with a slack loop for the roll range",
                  "unknown": "HX-12H connector place, cable length"}

# 6. camera (as v4 - v6)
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
    dd = (C_G[:3, :3] @ (np.asarray(target, float) / 1000.0)) + C_G[:3, 3]
    e1, e2 = Tc[:, 1] - Tc[:, 0], Tc[:, 2] - Tc[:, 0]
    h = np.cross(dd, e2); a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = -Tc[:, 0]
    u = f * (s * h).sum(1)
    qv = np.cross(s, e1); v = f * (qv @ dd)
    t = f * (e2 * qv).sum(1)
    return bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 0.999)).any())


def pix(p):
    p = (C_G[:3, :3] @ (np.asarray(p, float) / 1000.0)) + C_G[:3, 3]
    return [float(FPX * p[0] / p[2] + CX), float(FPX * p[1] / p[2] + CY)]


scene = np.concatenate([tris_of(m) for m in (body, cover, jaw_off, B_off, bracket, pointer_p, servo, crank_off, press_off)])
mask = np.zeros((H, W), np.uint8)
Tc = to_cam(scene)
Tc = Tc[(Tc[:, :, 2] > 0.005).all(1)]
uv = np.stack([FPX * Tc[:, :, 0] / Tc[:, :, 2] + CX, FPX * Tc[:, :, 1] / Tc[:, :, 2] + CY], -1)
for t in np.round(uv).astype(np.int32):
    cv2.fillConvexPoly(mask, t, 1)
ex = Z_FRONT + 1.6
out["6_camera"] = {"picture_hidden_pct": round(float(mask.mean() * 100), 1),
                   "spot_seen": {dd: not blocked(scene, [0, 0, ex + dd]) for dd in (20, 30, 50, 80)},
                   "seam_+-60mm_seen_pct_at_50": round(100 * float(np.mean([(not blocked(scene, [0, y, ex + 50])) and 0 <= pix([0, y, ex + 50])[0] < W
                                                                              and 0 <= pix([0, y, ex + 50])[1] < H for y in np.arange(-60, 60.1, 2.0)])), 1)}
img = np.full((H, W, 3), 255, np.uint8); img[mask.astype(bool)] = (43, 121, 232)
for dd in (20, 30, 50, 80):
    u = pix([0, 0, ex + dd])
    cv2.circle(img, (int(u[0]), int(u[1])), 4, (40, 160, 40) if out["6_camera"]["spot_seen"][dd] else (0, 0, 220), -1)
cv2.imwrite(str(HERE / "v7_camera.png"), img)
(HERE / "v7_parts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))

# ======================================================================= pictures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

COL = {"body": "#e8792b", "cover": "#f2b277", "jaw": "#1d9a4a", "bush": "#0b5d2a", "bracket": "#7b52c7", "servo": "#5b6470",
       "crank": "#2f6fb5", "pointer": "#f4e04d", "press": "#c0392b"}


def side(ax, items, title):
    for m, col, a in items:
        t = tris_of(m)
        ax.add_collection(PolyCollection(np.stack([t[:, :, 2], -t[:, :, 0]], -1), facecolors=col, edgecolors="none", alpha=a))
    ax.set_xlim(-8, 108); ax.set_ylim(-52, 28); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("z forward [mm]"); ax.set_ylabel("up [mm]"); ax.set_title(title, fontsize=9)


fig = plt.figure(figsize=(19, 11))
ax1 = fig.add_subplot(2, 2, 1)
side(ax1, [(body, COL["body"], 0.35), (servo, COL["servo"], 0.45), (bracket, COL["bracket"], 0.5), (pointer_p, COL["pointer"], 0.85),
           (at(jaw, Q_OFF), COL["jaw"], 0.25), (B_off, COL["jaw"], 0.15), (at(crank, Q_OFF), COL["crank"], 0.35), (at(press, Q_OFF), COL["press"], 0.5)],
     "side, OFF (vendor default 500): the press head is %.1f mm under the button" % (-out["press"]["head_top_past_button_top_mm (+ = pressing)"][f"{Q_OFF:.3f}"]))
ax2 = fig.add_subplot(2, 2, 2)
side(ax2, [(body, COL["body"], 0.35), (servo, COL["servo"], 0.45), (bracket, COL["bracket"], 0.5), (pointer_p, COL["pointer"], 0.85),
           (jaw, COL["jaw"], 0.25), (arm_B, COL["jaw"], 0.15), (crank, COL["crank"], 0.35), (press, COL["press"], 0.6)],
     "side, ON (q = %.2f rad): the dome presses the button %.1f mm" % (Q_ON, PRESS))
ax3 = fig.add_subplot(2, 2, 3, projection="3d")
for m, col in ((body, COL["body"]), (cover, COL["cover"]), (servo, COL["servo"]), (at(jaw, Q_OFF), COL["jaw"]), (B_off, COL["jaw"]), (bush, COL["bush"]), (bracket, COL["bracket"]),
               (pointer_p, COL["pointer"]), (at(press, Q_OFF), COL["press"])):
    t = tris_of(m)
    ax3.add_collection3d(Poly3DCollection(np.stack([t[:, :, 2], t[:, :, 1], -t[:, :, 0]], -1), facecolor=col, edgecolor=(0, 0, 0, 0.08), linewidths=0.2, alpha=0.95))
ax3.set_xlim(-5, 105); ax3.set_ylim(-45, 35); ax3.set_zlim(-50, 30); ax3.set_box_aspect((110, 80, 80)); ax3.view_init(elev=22, azim=-58)
ax3.set_xlabel("z forward"); ax3.set_ylabel("y"); ax3.set_zlabel("up"); ax3.set_title("assembled, from the front-left above (OFF)", fontsize=9)
ax4 = fig.add_subplot(2, 2, 4, projection="3d")
for m, col in ((body, COL["body"]), (cover, COL["cover"]), (servo, COL["servo"]), (at(jaw, Q_OFF), COL["jaw"]), (B_off, COL["jaw"]), (bush, COL["bush"]), (bracket, COL["bracket"]),
               (pointer_p, COL["pointer"]), (at(press, Q_OFF), COL["press"])):
    t = tris_of(m)
    ax4.add_collection3d(Poly3DCollection(np.stack([t[:, :, 2], t[:, :, 1], -t[:, :, 0]], -1), facecolor=col, edgecolor=(0, 0, 0, 0.08), linewidths=0.2, alpha=0.95))
ax4.set_xlim(-5, 105); ax4.set_ylim(-45, 35); ax4.set_zlim(-50, 30); ax4.set_box_aspect((110, 80, 80)); ax4.view_init(elev=-25, azim=125)
ax4.set_xlabel("z forward"); ax4.set_ylabel("y"); ax4.set_zlabel("up"); ax4.set_title("from below, the crank side (+y)", fontsize=9)
fig.suptitle("Laser end effector v7 (irc2026 body + U jaw + clamp, turned over: the jaw presses from below)", fontsize=12)
fig.savefig(HERE / "v7_preview.png", dpi=100, bbox_inches="tight", facecolor="white")

# exploded view with numbered parts in assembly order
EXP = [("1 body (on the wrist)", body, COL["body"], (0, 0, 0)), ("2 servo (from +y)", servo, COL["servo"], (0, 45, 0)),
       ("3 cover", cover, COL["cover"], (0, 75, 0)), ("4 crank (vendor)", at(crank, Q_OFF), COL["crank"], (0, 100, 0)),
       ("5 jaw: arm A + bar", at(jaw, Q_OFF), COL["jaw"], (0, 0, 70)), ("5 arm B", B_off, COL["jaw"], (0, -40, 0)), ("5 pivot bush", bush, COL["bush"], (0, -60, 0)),
       ("6 press screw + nuts", at(press, Q_OFF), COL["press"], (25, 0, 70)),
       ("7-8 bracket (irc ring + spine)", bracket, COL["bracket"], (-45, 0, 60)), ("7 pointer", pointer_p, COL["pointer"], (-45, 0, 60))]
fig = plt.figure(figsize=(17, 11))
ax = fig.add_subplot(1, 1, 1, projection="3d")
for name, m, col, off in EXP:
    mm = m.translate(list(off))
    t = tris_of(mm)
    ax.add_collection3d(Poly3DCollection(np.stack([t[:, :, 2], t[:, :, 1], -t[:, :, 0]], -1), facecolor=col, edgecolor=(0, 0, 0, 0.08), linewidths=0.2, alpha=0.95))
    bb = mm.bounding_box()
    c = [(bb[2] + bb[5]) / 2, (bb[1] + bb[4]) / 2, -bb[0] + 6]
    ax.text(c[0], c[1], c[2], name, fontsize=9, weight="bold")
# screws as arrows
for (x, y) in WRIST_SCREWS:
    ax.plot([BP_UP, BP_UP + 25], [y, y], [-x, -x], color="k", lw=1)
for (x, z) in COVER_SCREWS:
    ax.plot([z, z], [Y_COV[1] + 75, Y_COV[1] + 95], [-x, -x], color="k", lw=1)
for (x, y) in BR_SCREWS:
    ax.plot([BP_UP + 6 + 60, BP_UP + 6 + 85], [y, y], [-x + 45, -x + 45], color="k", lw=1)
ax.plot([SHAFT[2], SHAFT[2]], [-60, -85], [-SHAFT[0], -SHAFT[0]], color="k", lw=1)
ax.set_xlim(-5, 175); ax.set_ylim(-90, 120); ax.set_zlim(-60, 70); ax.set_box_aspect((180, 210, 130)); ax.view_init(elev=24, azim=-62)
ax.set_xlabel("z forward"); ax.set_ylabel("y"); ax.set_zlabel("up")
ax.set_title("v7 exploded, in assembly order (black lines = screw directions: 3 x M2 wrist, 4 x M3 cover, M3 pivot, 2 x M3 bracket)", fontsize=10)
fig.savefig(HERE / "v7_exploded.png", dpi=100, bbox_inches="tight", facecolor="white")
print("wrote", HERE / "v7_preview.png", HERE / "v7_exploded.png")
