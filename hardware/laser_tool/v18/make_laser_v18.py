#!/usr/bin/env python3
"""Laser end effector v18: v17 with looser M2 holes and thicker walls round the wrist screws.

User (12/08, screwing the v17 body onto the wrist): it cracked at the part that joins the arm; it is thin,
and the screw holes are in the right place but have no room. Measured on v17_body.stl (ray march, 
data/outputs/laser_check/wrist_walls.py): the wall round the head counterbores was 0.98 mm on the +y screw
(toward the body's +y face) and 1.3 mm on the other two (toward link5's centre screw pocket), 2.0-2.3 mm round
the through holes; the M2 holes were dia 2.4 (they print small: the bush's dia 2.4 was already too tight in v16).
Changes (every M2 hole of the tool, not only the cracked one):
  - M2 clearance dia 2.4 -> 2.8 (M2_CLEAR_R): the 3 wrist holes, arm A's 4, the pivot hole in the -y wall
    (the bush's was 2.8 already).
  - the wrist's head counterbores dia 4.4 -> 4.8 (M2_CBORE_R; an M2 pan / socket head is at most 4.0). Arm A's
    stay 4.4: they took the heads in the v14 fit, and 4.8 would thin arm A's wall to its centre hole 1.4 -> 1.2.
  - link5's centre screw pocket only CTR5_DEPTH = 3.0 deep (head assumed 2.0 tall, like the gripper horn's)
    instead of through the whole back plate: above it the wrist counterbores have solid walls.
  - a boss round each wrist screw, counterbore + 2.0 mm wall, from the disc face to the top of the back plate.
  - user (12/08, red hatching on a picture: "the right-hand screw place seen from the laser's side, reinforce it
    without touching anything"): the back plate's +y side (right, seen from the front) is filled out flat to the
    cover's outer face (Y_COV[1]), from the top of the back plate (X_UP) to just before the cover's top tabs
    (x 3.0), disc face to the top of the back plate. The +y counterbore then has 3.3 mm to the outside (v17 0.98).
Screws as before: 3 x M2 x 6, pan or socket head (not flat head); floor under the heads still 2.5 mm.

v17 (kept): v16 with a looser centring lip round the wrist's (link5) horn disc.

User (12/08, printed v16): the body would not go onto the wrist either ("그쪽도 안들어가져"): the
centring lip round link5's horn disc was still drawn with v14's 0.25 mm radial clearance (v15 widened only
arm A's seat). Changes:
  - LIP_CLEAR 0.25 -> 0.4 (dia 19.5 -> 19.8 inside), the same rule as arm A's seat: a round hole prints
    small. The lip's outside (HORN5_R + 2.0) stays, so its wall is 1.6 mm (was 1.75).
  - nothing else: the wrist M2 holes (dia 2.4) and everything in v16 are unchanged.
The disc's diameter (19.0) is still the vendor mesh's, not measured.

v16 (kept): v15 with the bracket bolts' nuts INSIDE (pockets on the -y cheek's INNER face), and
more material round the cover screws (the bottom ones would break through).

User (12/04, picture of the two hex pockets on the -y cheek's outer face): put the nuts inside; then (a sketch
on the cut through the bolt, rejecting a slot from the top) put them in from the side; the nut does not show outside.
Each nut sits in a hex pocket 5.8 AF (nut 5.5 + 0.3) x 2.7 deep (nut 2.4 + 0.3) in the cheek's inner face (the
face toward the spine), pushed in sideways before the bracket goes in; the spine then covers the pocket. The
bolt hole goes on through the 1 mm outer wall (user, 12/04: "make a hole here"; first drawn blind). The -y cheek is
5.0 thick (was 4.0, outward). Tightened, the nut is pulled onto the spine's face and clamps the spine to the +y
cheek; the pocket only keeps the nut from turning. Bolts M3 x 16 (were x 18): from the head on the +y face the
end reaches 0.45 mm past the nut and stays 2.3 mm short of the outer face (an M3 x 18 would too, 0.3 mm).

v15 (kept): v14 after the user's first print and fit (12/04).

User (12/04, printed and assembled v14): the servo has play in its room; the round seat where the jaw goes
onto the servo's horn disc was a little too tight and would not go on; the thin plate that holds the
jaw (arm B) ended as if cut off at one end. Changes:
  - FIT 0.3 -> 0.1: the servo room (and the walls placed from it) 0.1 mm off the case all round.
    The straight-walled room came out true to size, so 0.3 was play.
  - arm A's seat on the horn disc: radial clearance 0.25 -> 0.4 (dia + 0.3). A round hole prints
    smaller than drawn (FDM), the room did not. The centring lip on link5's disc keeps 0.25 (not reported).
  - the cross bar's two ends rounded (half round, r = half the bar's height, 3 mm) instead of square,
    so arm B (a hull of its hub and the bar's end) ends round, and arm A's join too. The press face
    block reaches 1.5 mm into the bar so it still sits on the rounded end. Screws unchanged (1.3 mm walls).

v14 (kept): no press tip; a FLAT press face on the cross bar, level with the pointer at ON.

User (12/03): remove the press tip and finish it flat; the jaw swings on an arc, so it does not come
straight up but at a slant; set the jaw's angle so that it presses cleanly when it closes.
Why it works: a flat face on the rounded button touches only the button's top and pushes along the
face's normal, whatever the direction it comes from; the face is set level with the pointer (normal
straight up) exactly at ON, so the push is straight up although the jaw arrives about 20 deg off. The face
covers the whole 43-50 mm button window: one jaw file, no measuring of the button's place. Limit: a
flat face can press only as far as the button stands out of the pointer body (0.5 mm assumed): ON
presses 0.4 mm, the face stays 0.1 mm off the body.

v13 (kept): a hemispherical press tip, placed exactly on the measured button.

User (12/03): a hemisphere may be better, or make it press exactly. The tip is a hemisphere r 2.2 (a bit
more than the button, assumed dia 4) whose top is the press point, on a dia 4.4 stem leaning along the
tip's motion. Placing it exactly: along the pointer, run with --button <mm from the pointer's front>
(caliper) to get one jaw at that place; sideways, leave the ring's ear screws loose, raise the servo to
ON slowly: the tip on the rounded button turns the pointer in the ring until the button's top sits on the
tip; then tighten. Depth: the ON pulses. A narrow tip never reaches the pointer body round the button,
so the highest pulse goes back to ON + 0.7 mm.

v12 (kept): v11 with a gently domed press pad instead of the small round nub.

User (12/03): the button itself is rounded, so a small round tip can slip off it; make only the middle
gently convex. The pad: dia 5 stem leaning along the tip's motion; its face, cut from a sphere of radius 6, looks
straight at the button (a face tilted with the stem met the pointer body first). Offset d off the button centre tilts the push by about d / (8 + button radius)
instead of d / (1.6 + button radius). A wider face can reach the pointer body round the button when
pressed deep, so the highest pulse is cut where the face would touch the body.

v11 (kept): v10 with a PRINTED press nub instead of the press screw and nuts.

User (12/03): make the part that presses the button 3D-printed, with the jaw's closing motion in mind.
The nub is part of the jaw (arm A + bar): a dome tip r 1.6 on a stem that leans along the way the tip
moves at ON (it pushes along its own axis), on a cone foot. No slot, no screw, no nuts. The press depth
is set by the ON pulses (0.16 mm a pulse); the place along the pointer is fixed per print, so the jaw
comes in three files (button 44, 47, 50 mm from the pointer's front, +-1.5 mm each): print the one
nearest the measured button.

v10 (kept): v9 without the vendor crank: arm A sits on the servo's own horn disc.

User (12/03): fit our part to the servo itself; re-using the old crank is awkward, and the gripper has to
come apart completely anyway. The horn disc (vendor mesh): dia 19.2 x 5, 4 holes dia 2.4 on a 14 mm circle,
centre screw, about 25 spline teeth. Arm A covers the disc 1.2 mm deep (centring) and is held by
4 x M2 x 6 into the disc's holes. The horn is put back on the spline at the tooth nearest the jaw's OFF
angle (half a tooth = +-0.13 rad is checked).
The servo is held by its own screw point: the brass insert on its bottom, on the output axis (user's photo
12/03; the lower case, bottom cover, pads and insert are part of the palm frame's mesh). One M2 x 14 goes
through arm B's bush and the body's -y wall into it: it pulls the servo onto the wall and is arm B's pivot,
exactly on the output axis. The 4 corner screws on the bottom close the servo case and are left alone.
The servo cable: plug through a window in the -y wall, down outside the wall (cable-tie lug), back under
the body to the wrist.

v9 (kept): 
Why (12/03): v6-v8 used a box for the HX-12H (35.2 x 31 x 26.2 from hardware.yaml with the axes
mixed up) and the crank r_link. The palm mesh shows the real servo: case 35 x 26.1 x 18.4 (along the
shaft), shaft centred in the 26.1 width and 9 mm from one end of the 35 length, horn disc dia 19.2 x 5,
two cable connectors standing 7.8 mm out of the bottom face (31.2 = 18.4 + 5 + 7.8 is the yaml's 31).
The crank on the servo horn is l_link (the mirror of r_link). v9 cuts these parts out of the mesh,
stands the servo with its length vertical (shaft 9 mm under its top end), gives the connectors a pocket
and the plug a window in the -y wall, and checks every screw with a whole screwdriver (shaft + handle)
against the parts and the robot's wrist, camera and link3/link4.

v8 (kept): 
Changes from v7 (make_laser_v7.py):
  - the bracket's spine slides into a channel (two side cheeks + roof) that stands forward from the
    body's back plate, and 2 x M3 x 18 bolts go sideways (y) through cheek - spine - cheek into nuts
    in hex pockets (green in the sketch). The spine's back end stops on the back plate. Undo the 2
    bolts and the bracket + pointer slide out forward (charging). No flange, no inserts.
  - a curved cradle on the body's top wall under the pointer, 0.3 mm off it (orange in the sketch):
    carries the pointer's weight and keeps the bracket from tipping.

The rest as v7: the irc2026 end effector (body + U-shaped jaw + clamp bracket) rebuilt for ROSpider.

User's direction (12/03, option B): take the irc2026 final simple end effector, turn it over so the
jaw closes from BELOW and presses the button, keep the laser clamp that sticks out horizontally as it
is, and let the unit go straight out from the wrist. Parts:

  1. body    a closed box bolted to the wrist's horn disc (3 x M2 on the 14 mm circle, centring lip
             around the disc). The HX-12H servo sits inside, under the pointer, shaft sideways (y).
  2. cover   the box's +y wall, with the hole for the horn. 4 x M3 self-tapping screws.
  3. jaw     U-shaped, as irc 02_jaw, in two printed parts. Arm A + cross bar: arm A sits on the
             servo's horn disc (skirt round it) with 4 x M2 (v10; v7-v9 used the vendor crank).
             Arm B: a separate arm screwed to the bar's -y end (2 x M3), turning on a bush
             screwed into the body's -y wall. (One rigid U cannot go on: arm A goes onto the
             disc along -y, arm B's pivot along +y.)
             The cross bar runs under the pointer and carries the press screw (M3 button head,
             dome up) in a slot, so the press point can be set anywhere 43-50 mm from the front.
  4. bush    pivot bush for arm B (5.0 x 5.4).
  5. bracket the irc2026 03_bracket_v6 clamp, cut from its STL UNCHANGED (split ring, two M3 ear
             screws, front stop lip with the beam hole), on a new spine that slides into the
             body's channel and is held by 2 sideways M3 bolts (v8). The pointer goes into the
             bracket on the bench; the bracket comes off for charging (2 screws).

Frame: gripper_link, mm: z = tool axis forward, +x = world DOWN in the walking pose (camera above at
x -40.6), y sideways. Nothing is measured, printed or fitted. Unknowns are listed in v18_parts.json.

  v18_body.stl, v18_cover.stl, v18_jaw.stl, v18_arm_b.stl, v18_bush.stl, v18_bracket.stl, v18_assembly.stl,
  v18_preview.png, v18_camera.png, v18_parts.json (assembly steps: render_steps.py v18 -> v18_steps.png)
  irc_clamp_ring.stl  (the part cut from irc2026 03_bracket_v6_print.stl, kept so this runs without the archive)

Run (Isaac container):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v18/make_laser_v18.py'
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
import manifold3d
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
BTN_NOM = 47.0
BTN_VARIANTS = (43.0, 46.5, 50.0)            # button places checked (one jaw covers them all)
FACE_Y, FACE_CH = 3.5, 0.8                   # flat face half-width, edge chamfer
BTN_R = 2.0                                  # button radius (assumed dia 4)
CLIP_FROM_FRONT, CLIP_W, CLIP_H = 45.0, 6.0, 3.5
# ---- servo HX-12H: the REAL shape cut out of the vendor palm mesh (gripper_link) + the real crank
SERVO_M = 36.3
FIT = 0.1                                   # v16 (print 12/04): 0.3 left the servo loose
SEAT_CLEAR = 0.4                            # v16: arm A's round seat on the horn disc (v14 0.25: too tight printed)
LIP_CLEAR = 0.4                             # v17 (user 12/08): the body's centring lip round link5's horn disc (0.25 would not go on)
M2_CLEAR_R = 1.4                            # v18 (user 12/08, cracked screwing on): M2 clearance dia 2.8 (2.4 prints small)
M2_CBORE_R = 2.4                            # v18: M2 head counterbore dia 4.8 (head <= 4.0; was 4.4)
CTR5_DEPTH = 3.0                            # v18: link5's centre screw head pocket depth (was through the back plate)
WRIST_WALL = 2.0                            # v18: wall round the wrist counterbores (was 0.98 at the +y screw)


def _palm_components():
    T = D["mesh_of"]("gripper_link") * 1000.0
    u, inv = np.unique(np.round(T.reshape(-1, 3), 3), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    par = list(range(len(u)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b_, c in F:
        for x, y in ((a, b_), (b_, c)):
            rx, ry = find(int(x)), find(int(y))
            if rx != ry:
                par[rx] = ry
    roots = np.array([find(i) for i in range(len(u))])
    comp = roots[F[:, 0]]
    return [T[comp == r].reshape(-1, 3) for r in sorted(set(comp.tolist()))]


PAL = _palm_components()
_sz = lambda P: P.max(0) - P.min(0)
P_CASE = [P for P in PAL if 30 < _sz(P)[1] < 40 and P.min(0)[0] > 0]
P_HORN = [P for P in PAL if 18 < _sz(P)[1] < 20.5 and 18 < _sz(P)[2] < 20.5 and P.max(0)[0] < 2]
P_BOSS = [P for P in PAL if 15 < _sz(P)[1] < 16.5 and 15 < _sz(P)[2] < 16.5]
P_CONN = [P for P in PAL if P.min(0)[0] > 19 and _sz(P)[0] > 7 and P.max(0)[1] < 7 and _sz(P)[2] > 7]
assert len(P_CASE) == 2 and len(P_HORN) == 1 and len(P_BOSS) == 1 and len(P_CONN) == 2, [len(P_CASE), len(P_HORN), len(P_BOSS), len(P_CONN)]
_lj = [jj for jj in D["joints"].values() if jj.find("child").get("link") == "l_link"][0]
AX_X, AX_Y, AX_Z = [float(v) * 1000 for v in _lj.find("origin").get("xyz").split()]   # the horn's axis (l_joint) in the palm
CASE_LO, CASE_HI = np.min([P.min(0) for P in P_CASE], 0), np.max([P.max(0) for P in P_CASE], 0)
X_TOP_P = CASE_LO[0]                                    # case face under the horn (palm x)
# palm -> gripper: palm -y (case length, short end at +y) -> +x (down), palm -x (shaft, toward the horn) -> +y, palm -z -> z
YS = 10.1                                               # horn face (case top) in y
# The lower case (palm x 19.4-25), the stepped bottom cover with its two pads and the brass insert are merged
# into the palm frame's mesh; read off its sections (12/03), relative to the horn axis, palm frame:
CASE_REL = ((X_TOP_P, 25.0), (-27.6, 9.6), (-12.9, 13.6))          # main case incl. the corner screw bosses
STEP_REL = ((25.0, 27.2), (-24.5, 6.8), (-10.3, 10.6))             # bottom cover
PADS_REL = [((27.2, 28.45), (-22.3, -13.6), (-8.4, 9.4)), ((27.2, 28.45), (-7.5, 5.4), (-8.4, 9.4))]   # pads; the connectors sit between them
P_INS = [P for P in PAL if P.min(0)[0] > 24 and 4.5 < _sz(P)[1] < 5.5 and 4.5 < _sz(P)[2] < 5.5]          # brass insert on the axis (photo 12/03)
assert len(P_INS) == 1
XS = 9.8 + CASE_REL[1][1]                               # the case's short end 0.3 under the top wall
ZS = 4.3 + CASE_REL[2][1]                               # the case 4.3 in front of the back plate
M_PG = np.array([[0, -1, 0, XS + AX_Y], [-1, 0, 0, YS + X_TOP_P], [0, 0, -1, ZS + AX_Z]], float)


def hull_g(Ps):
    return Manifold.batch_hull([Manifold.hull_points((P @ M_PG[:, :3].T + M_PG[:, 3]).tolist()) for P in Ps])


def pbox(xr, yr, zr):
    """a box given in the palm frame relative to the horn axis (y, z) -> gripper frame"""
    C = np.array([[x, AX_Y + y, AX_Z + z] for x in xr for y in yr for z in zr])
    G_ = C @ M_PG[:, :3].T + M_PG[:, 3]
    lo_, hi_ = G_.min(0), G_.max(0)
    return Manifold.cube((hi_ - lo_).tolist()).translate(lo_.tolist())


servo_case = pbox(*CASE_REL) + pbox(*STEP_REL) + pbox(*PADS_REL[0]) + pbox(*PADS_REL[1])
insert = hull_g(P_INS)
horn = hull_g(P_HORN) + hull_g(P_BOSS)
conns = [hull_g([P]) for P in P_CONN]
conns.sort(key=lambda m: m.bounding_box()[2])           # [rear, front]
servo = servo_case + insert + horn + conns[0] + conns[1]
_b = pbox(*CASE_REL).bounding_box()
S_X, S_Y, S_Z = (_b[0], _b[3]), (_b[1], _b[4]), (_b[2], _b[5])
CB = [m.bounding_box() for m in conns]
# the connectors sit in a recess of the bottom cover, between the pads (photo 12/03): open it so the plug can mate
_rx = (min(c[0] for c in CB) - 0.3, max(c[3] for c in CB) + 0.3)
_rz = (min(c[2] for c in CB) - 0.3, max(c[5] for c in CB) + 0.3)
servo_case = servo_case - Manifold.cube([_rx[1] - _rx[0], 12.0, _rz[1] - _rz[0]]).translate([_rx[0], min(c[1] for c in CB) - 3.0, _rz[0]])
servo = servo_case + insert + horn + conns[0] + conns[1]
SHAFT = np.array([XS, YS, ZS])
HORN_R = float(_sz(P_HORN[0])[1]) / 2
HORN_TOP = YS + (X_TOP_P - P_HORN[0].min(0)[0])        # the horn disc's outer face (y)
HORN_SCREW = (2.3, 2.0)                                 # horn's centre screw head: radius, height above the disc (assumed)
SEAT = 1.2                                              # arm A covers the disc this deep (centring)
# ---- wrist: link5's horn disc (vendor mesh, NOT measured): dia 19, 4 holes on a 14 mm circle at 0/90/180/270 deg
HORN5_R, HORN5_PCD_R = 9.5, 7.0
WRIST_SCREWS = ((-7.0, 0.0), (0.0, 7.0), (0.0, -7.0))       # the 4th hole (+7, 0) is under the top wall: no driver path
# ---- layout
Z_TAIL = 10.0
Z_FRONT = Z_TAIL + LASER_L
Z_BTN = Z_FRONT - BTN_NOM
Z_SLOT = (Z_FRONT - BTN_RANGE[1], Z_FRONT - BTN_RANGE[0])
# body walls
BP = 4.0                             # back plate (servo region)
BP_UP = 6.5                          # back plate above the top wall (inserts, wrist screw counterbores)
X_TOPW = (7.3, S_X[0] - FIT)         # top wall, 0.8 under the pointer
X_BOT = (S_X[1] + FIT, S_X[1] + FIT + 2.5)
Y_INS = insert.bounding_box()[1]                # brass insert's end: the servo is pulled onto the wall here
Y_WALL = (Y_INS - 4.0, Y_INS)                    # -y wall, 4 thick; the M2 pivot screw goes through it into the insert
Y_COV = (S_Y[1] + FIT, S_Y[1] + FIT + 2.5)      # cover
Z_FW = (S_Z[1] + FIT, S_Z[1] + FIT + 2.5)       # front wall
X_UP = -20.0                         # top of the back plate (= top of the channel roof)
CH_Z = (BP_UP, 32.0)                 # channel for the spine, from the back plate forward
CH_IN_Y, CH_T, ROOF_X = 4.65, 4.0, (-20.0, -17.15)
CH_T_N = 5.0                                 # v16: the -y cheek, thicker: the nut pocket on its inner face
NUT_DEPTH = 2.4 + 0.3                        # M3 nut 2.4 thick + 0.3, from the inner face outward
NUT_AF = 5.5 + 0.3                           # across flats + 0.3
BOLT_END = -(CH_IN_Y + CH_T_N) - 1.0         # v16 (user, 12/04): the bolt hole goes through the outer wall too
BOLT_L = 16.0                                # M3 x 16
BOLTS = ((-12.2, 12.5), (-12.2, 26.5))     # (x, z) of the 2 sideways M3 x 18 bolts
CRADLE_GAP = 0.3
# jaw
SHIFT = 3.6                          # the jaw goes on 3.6 mm to +y (skirt 1.2 + the centre screw head 2.0 + 0.4), then -y onto the disc
A_Y = (HORN_TOP - SEAT, HORN_TOP + 5.0)          # arm A: 5 mm plate on the disc + 1.2 mm skirt round it
A_HOLES = [(7.0 * math.cos(math.radians(a)), 7.0 * math.sin(math.radians(a))) for a in (45, 135, 225, 315)]   # (dx, dz) from the shaft
B_Y = (Y_WALL[0] - 0.2 - 5.0, Y_WALL[0] - 0.2)   # arm B: 5 thick, a separate part, 0.2 off the -y wall
BAR_X_TOP = 12.0                     # cross bar top at ON
BAR_T = 6.0
BAR_Z = (Z_SLOT[0] - 1.7 - 2.5, Z_SLOT[1] + 1.7 + 2.5)
# press screw: M3 x 12 button head, dome up; nut above the bar sets the height, nut below locks
HEAD_D, HEAD_H, NUT_AF, NUT_H = 5.7, 1.65, 5.5, 2.4
PRESS = 0.4                                  # flat face: press less than the button stands out (0.5 assumed)
TIP = np.array([LASER_D / 2 + BTN_H - PRESS, 0.0, Z_BTN])
Q_OFF, Q_ON, Q_LO = 0.0, 0.25, -0.45
SPLINE = 0.13                        # +- half a spline step (assumed 24-25 teeth): the jaw may sit this much off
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
horn = horn + cyl("y", SHAFT, HORN_SCREW[0], (HORN_TOP - 0.01, HORN_TOP + HORN_SCREW[1]))   # + the centre screw head
servo = servo + horn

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
# v16 (user, 12/04: "the screw will break through here, give more room below; the cover too"): v15's bottom
# pilot (dia 2.5 at x X_BOT[1] + 1.5) left 0.25 mm under it, and the cover's bottom tab hole and countersink
# cut its edge. Now the bottom bosses and tabs reach 2.5 mm further down (X_BOT[1] + 5.5) with the screw at
# X_BOT[1] + 2.2 (>= 2 mm under the pilot, the countersink inside the tab); the top screws 0.35 lower (the
# countersink inside the tab's top edge); tabs and bosses 7.6 wide (were 6.6) round the 6.4 countersink.
CS_TOP_X, CS_BOT_X = 7.0, X_BOT[1] + 2.2
CS_BOT_END = X_BOT[1] + 6.0
TAB_HW = 3.8
# screw lengths and pilots (v16): an M3 x 10 into a 6 mm boss came out of its far side (bottom), and the top
# bosses (4.2 mm, next to the pointer) were shorter than their 5.5 mm pilot. Now: top M3 x 6 flat head (3.5 into
# the body, pilot 4.5, the boss follows the pointer's circle), bottom M3 x 8 (5.5 in, pilot 6.0, boss 7.0 deep)
CS_LEN = {"top": 6.0, "bottom": 8.0}
CS_PILOT = {"top": 4.5, "bottom": 6.0}
CS_BOSS = {"top": 7.7, "bottom": 7.0}            # boss depth from the cover's face (top: cut by the pointer's circle)
COVER_SCREWS = [(CS_TOP_X, 7.5), (CS_TOP_X, Z_FW[1] - 4.0), (CS_BOT_X, 7.5), (CS_BOT_X, Z_FW[1] - 4.0)]
for (x, z) in COVER_SCREWS:
    if x < 10:
        body += box((3.8, X_TOPW[1]), (Y_COV[0] - CS_BOSS["top"], Y_COV[0]), (z - TAB_HW, z + TAB_HW)) \
            - cyl("z", (0, 0), LASER_D / 2 + CRADLE_GAP, (z - TAB_HW - 1, z + TAB_HW + 1), SEG)
    else:
        body += box((X_BOT[0], CS_BOT_END), (Y_COV[0] - CS_BOSS["bottom"], Y_COV[0]), (z - TAB_HW, z + TAB_HW))
# channel for the bracket's spine: two cheeks and a roof, open underneath (the pointer is 0.9 below the spine)
for sgn in (+1, -1):
    body += box((ROOF_X[0], -7.4), sorted([sgn * CH_IN_Y, sgn * (CH_IN_Y + (CH_T if sgn > 0 else CH_T_N))]), (0.0, CH_Z[1]))
body += box(ROOF_X, (-(CH_IN_Y + CH_T_N), CH_IN_Y + CH_T), (0.0, CH_Z[1]))
# cradle under the pointer on the top wall (curved, 0.3 mm off the pointer), from the back plate to the front wall
body += box((3.6, X_TOPW[0] + 0.01), (-5.5, 5.5), (BP_UP - 0.01, Z_FW[1])) - cyl("z", (0, 0), LASER_D / 2 + CRADLE_GAP, (0.0, Z_FW[1] + 1), SEG)
# v18: a boss round each wrist screw (the +y one had 0.98 mm between its counterbore and the body's +y face)
for (x, y) in WRIST_SCREWS:
    body += cyl("z", (x, y), M2_CBORE_R + WRIST_WALL, (0.0, BP_UP), SEG)
# v18 (user 12/08, red hatching): the back plate's +y side filled out flat to the cover's outer face
SIDE_RIB = ((X_UP, 3.0), (Y_COV[0] - 0.01, Y_COV[1]), (0.0, BP_UP))
body += box(*SIDE_RIB)
# centring lip around link5's horn disc
body += cyl("z", (0, 0), HORN5_R + 2.0, (-1.5, 0.01), SEG) - cyl("z", (0, 0), HORN5_R + LIP_CLEAR, (-2.0, 0.5), SEG)
# holes
body -= box((S_X[0] - FIT, S_X[1] + FIT), (Y_WALL[1], Y_COV[0] + 1.0), (S_Z[0] - FIT, S_Z[1] + FIT))   # servo room (whole case + pads), open to +y
PLUG_WIN = ((CB[0][0] - 0.2, CB[0][3] + 0.8), (Y_WALL[0] - 1, Y_WALL[1] + 0.5), (CB[0][2] - 0.4, CB[0][5] + 0.4))
body -= box(*PLUG_WIN)                                                     # the plug goes in through the -y wall (rear connector)
# servo cable: plug (7 mm past the connector) through the window, down outside the -y wall, back under the body
CABLE_W = 4.0                                                              # envelope of the 3-wire cable (assumed)
PX, PZ = (CB[0][0] + 0.4, CB[0][3] - 0.4), (CB[0][2] + 0.4, CB[0][5] - 0.4)
zc = (PZ[0] + PZ[1]) / 2
CY = (Y_WALL[0] - 0.2 - CABLE_W, Y_WALL[0] - 0.2)                         # cable's y band outside the wall
CX_UNDER = (X_BOT[1] + 0.2, X_BOT[1] + 0.2 + CABLE_W)
plug = box(PX, (CB[0][1] - 7.0, CB[0][1]), PZ)
cable = plug + box((PX[0], CX_UNDER[1]), CY, (zc - 2.0, zc + 2.0)) + box(CX_UNDER, CY, (-12.0, zc + 2.0))
# cable-tie lug on the -y wall just in front of the cable's way down (tie through the slot, round the cable)
TIE = ((36.0, 42.0), (Y_WALL[0] - 4.0, Y_WALL[0] + 0.01), (zc + 2.5, zc + 7.5))
body += box(*TIE)
body -= box((TIE[0][0] - 1, TIE[0][1] + 1), (Y_WALL[0] - 2.9, Y_WALL[0] - 1.1), (zc + 3.5, zc + 6.5))   # slot 3 x 1.8 for a 2.5 mm tie
for (x, y) in WRIST_SCREWS:
    body -= cyl("z", (x, y), M2_CLEAR_R, (-2.0, BP_UP + 1.0))              # M2 clearance 2.8 (v18; was 2.4)
    body -= cyl("z", (x, y), M2_CBORE_R, (2.5, BP_UP + 1.0))               # head counterbore dia 4.8 from 2.5 (v18; was 4.4)
body -= cyl("z", (0, 0), 3.5, (-2.0, CTR5_DEPTH))                          # link5 horn's own centre screw head (v18: a pocket, not through)
for (x, z) in BOLTS:
    body -= cyl("y", (x, 0, z), 1.7, (BOLT_END, CH_IN_Y + CH_T + 1))                       # M3 clearance, through both cheeks
    # nut (v16): hex pocket in the -y cheek's INNER face, open toward the spine; the outer face stays closed
    body -= hexprism("y", (x, 0, z), (-CH_IN_Y - NUT_DEPTH, -CH_IN_Y + 0.5), NUT_AF)
for (x, z) in COVER_SCREWS:
    body -= cyl("y", (x, 0, z), 1.25, (Y_COV[0] - CS_PILOT["top" if x < 10 else "bottom"], Y_COV[0] + 1.0))   # M3 self-tapping pilot dia 2.5
body -= cyl("y", SHAFT, M2_CLEAR_R, (Y_WALL[0] - 1.0, Y_WALL[1] + 1.0))   # M2 clearance 2.8 (v18): pivot screw into the servo's brass insert

# ======================================================================= 2. cover
cover = box((X_TOPW[0], X_BOT[1]), Y_COV, (0.0, Z_FW[1]))
for (x, z) in COVER_SCREWS:
    if x < 10:
        cover += box((3.2, X_TOPW[0] + 0.01), Y_COV, (z - TAB_HW, z + TAB_HW))
    else:
        cover += box((X_BOT[1] - 0.01, CS_BOT_END), Y_COV, (z - TAB_HW, z + TAB_HW))
    cover -= cyl("y", (x, 0, z), 1.7, (Y_COV[0] - 1, Y_COV[1] + 1))
    cover -= Manifold.cylinder(1.75, 1.7, 3.2, 32).rotate([-90.0, 0.0, 0.0]).translate([x, Y_COV[1] - 1.75 + 0.01, z])   # countersink: M3 flat head flush
cover -= cyl("y", SHAFT, HORN_R + 0.6, (Y_COV[0] - 1, Y_COV[1] + 1))

# ======================================================================= 3. jaw (built at ON)
def bar_stadium(y_range):
    """the cross bar's profile (x-z) with half-round ends, extruded along y over y_range"""
    r = BAR_T / 2
    xc = BAR_X_TOP + r
    return Manifold.batch_hull([cyl("y", (xc, 0, BAR_Z[0] + r), r, y_range, SEG), cyl("y", (xc, 0, BAR_Z[1] - r), r, y_range, SEG)])


bar = bar_stadium((B_Y[1], A_Y[1]))
# arm A: a round plate on the horn disc (skirt 1.2 mm round it), 4 x M2 x 6 into the disc, joined to the bar's end
bar_end_A = bar_stadium(A_Y)
arm_A = Manifold.batch_hull([cyl("y", SHAFT, 12.0, A_Y), bar_end_A])
arm_A -= cyl("y", SHAFT, HORN_R + SEAT_CLEAR, (A_Y[0] - 1, HORN_TOP), SEG)       # seat for the disc
for (dx, dz) in A_HOLES:
    c = (SHAFT[0] + dx, 0, SHAFT[2] + dz)
    arm_A -= cyl("y", c, M2_CLEAR_R, (A_Y[0] - 1, A_Y[1] + 1))             # M2 clearance 2.8 (v18; was 2.4)
    arm_A -= cyl("y", c, 2.2, (A_Y[1] - 2.0, A_Y[1] + 1))                  # head counterbore 4.4 x 2 (kept: wall to the centre hole)
arm_A -= cyl("y", SHAFT, 3.4, (A_Y[0] - 1, A_Y[1] + 1))                    # horn screw: head and driver
# arm B (separate part): hub round the pivot joined to the bar's -y end face by 2 x M3 x 10 self-tapping
B_SCREWS = ((BAR_X_TOP + BAR_T / 2, BAR_Z[0] + 3.5), (BAR_X_TOP + BAR_T / 2, BAR_Z[1] - 3.5))
hub_B = cyl("y", SHAFT, 7.5, B_Y)
arm_B = Manifold.batch_hull([hub_B, bar_stadium(B_Y)])
arm_B -= cyl("y", SHAFT, 2.7, (B_Y[0] - 1, B_Y[1] + 1))                   # rides on the bush (dia 5.0 + 0.4)
for (x, z) in B_SCREWS:
    arm_B -= cyl("y", (x, 0, z), 1.7, (B_Y[0] - 1, B_Y[1] + 1))
    bar -= cyl("y", (x, 0, z), 1.25, (B_Y[1] - 0.5, B_Y[1] + 8.0))        # pilot 2.5 x 8 in the bar end
jaw = arm_A + bar
# keep the jaw off the cover screw heads and the body: nothing inside the body's y range except the bar
# ======================================================================= 4. pivot bush
bush = cyl("y", SHAFT, 2.5, (B_Y[0] - 0.2, Y_WALL[0]))                   # clamped to the wall by the screw; B turns on it
# M2 bore dia 2.8 (v16, user 12/04: the M2 went in hard through the printed dia 2.4; a small round hole prints small)
BUSH_BORE_R = 1.4
bush -= cyl("y", SHAFT, BUSH_BORE_R, (B_Y[0] - 2, Y_WALL[0] + 1), SEG)

# printed press nub, part of the jaw, at ON: dome tip at the press point, stem along the tip's direction of motion
def _rot_z_to(a):
    a = np.asarray(a, float) / np.linalg.norm(a)
    zz = np.array([0.0, 0.0, 1.0]); v = np.cross(zz, a); c = float(zz @ a)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def flat_pad():
    """a block on the cross bar whose top face is level (normal -x) at ON, 0.4 mm into the button, over the
    whole button window (43-50 mm from the front, +- the button radius + 1 mm); top edges chamfered"""
    zf = (Z_FRONT - BTN_RANGE[1] - BTN_R - 1.0, Z_FRONT - BTN_RANGE[0] + BTN_R + 1.0)
    x0 = TIP[0]
    top = box((x0, x0 + 0.01), (-FACE_Y + FACE_CH, FACE_Y - FACE_CH), (zf[0] + FACE_CH, zf[1] - FACE_CH))
    mid = box((x0 + FACE_CH, x0 + FACE_CH + 0.01), (-FACE_Y, FACE_Y), zf)
    return Manifold.batch_hull([top, mid]) + box((x0 + FACE_CH, BAR_X_TOP + 1.5), (-FACE_Y, FACE_Y), zf), zf


nub, FACE_Z = flat_pad()
NUB_AX = np.array([1.0, 0.0, 0.0])
NUBS = {ff: nub for ff in BTN_VARIANTS}
screw_nom = nub
press = nub

# ======================================================================= 5. bracket = irc ring + spine
SPINE_X = (-17.0, -7.4)
spine = box(SPINE_X, (-4.5, 4.5), (BP_UP, 80.0))
spine += (box(SPINE_X, (-4.5, 4.5), (79.0, 80.0)) + box((-10.6, -7.4), (-4.5, 4.5), (91.0, 92.0))).hull()
for (x, z) in BOLTS:
    spine -= cyl("y", (x, 0, z), 1.7, (-6.0, 6.0))
bracket = ring + spine                                          # spine stays above x -7.4: the irc bore (r 7.2) is not touched

# ======================================================================= pointer (nominal) with clip and button
pointer = cyl("z", (0.0, 0.0), LASER_D / 2, (Z_TAIL, Z_FRONT), 48)
btn = cyl("x", (0, 0, Z_BTN), 2.0, (LASER_D / 2 - 0.5, LASER_D / 2 + BTN_H))
CLIP = {s: box((-CLIP_W / 2, CLIP_W / 2), sorted([s * (LASER_D / 2 - 0.5), s * (LASER_D / 2 + CLIP_H)]), (Z_TAIL, Z_FRONT - CLIP_FROM_FRONT)) for s in (+1, -1)}
pointer_p = pointer + CLIP[+1]           # the clip side is not known: both sides are checked
pointer_m = pointer + CLIP[-1]

# ======================================================================= checks
out = {"frame": "gripper_link, mm (+x = world down)", "shaft_mm": [round(float(v), 1) for v in SHAFT]}
R_TIP = float(np.linalg.norm((TIP - SHAFT) * [1, 0, 1]))
# highest angle before the pad's face touches the pointer body outside the button's circle
pz_nom = pointer - cyl("x", (0, 0, Z_BTN), BTN_R, (0.0, 20.0))
Q_BODY = Q_ON
while ov(at(nub, Q_BODY + 0.002), pz_nom) == 0 and Q_BODY < Q_ON + 0.2:
    Q_BODY += 0.002
Q_MAX = round(max(Q_ON, min(Q_ON + OVER / R_TIP, Q_BODY - 0.004)), 3)   # never above ON if the face would reach the body
out["press"] = {
    "radius_shaft_to_press_point_mm": round(R_TIP, 1),
    "push_direction_from_straight_up_deg": round(math.degrees(math.atan2(SHAFT[0] - TIP[0], TIP[2] - SHAFT[2])), 1),
    "flat_face": {"covers_button_centres_from_front_mm": list(BTN_RANGE), "size_mm (along the pointer x across)": [round(FACE_Z[1] - FACE_Z[0], 1), 2 * FACE_Y],
                  "level_at": "ON", "tilt_while_pressing_the_last_0.4_mm_deg": round(math.degrees(PRESS / R_TIP / math.cos(math.atan2(SHAFT[0] - TIP[0], TIP[2] - SHAFT[2]))), 2)},
    "push_on_the_button": "along the face normal = straight up at ON (the jaw arrives about 20 deg off; only the contact slides)",
    "slide_on_the_button_while_pressing_mm (touch -> ON, 0.4 mm deep)": round(PRESS * math.tan(math.atan2(SHAFT[0] - TIP[0], TIP[2] - SHAFT[2])), 2),
    "face_touches_the_body_past_the_button_top_mm (button stands out 0.5, assumed)": round(float(LASER_D / 2 + BTN_H - tf(TIP[None, :], jaw_T(Q_BODY))[0][0]), 2),
    "head_top_past_button_top_mm (+ = pressing)": {f"{q:.3f}": round(float(LASER_D / 2 + BTN_H - tf(TIP[None, :], jaw_T(q))[0][0]), 2)
                                                  for q in (Q_LO, Q_OFF, Q_ON, Q_MAX)},
    "travel_per_pulse_mm": round(R_TIP * RPT, 2),
    "force_at_the_button_if_the_servo_stalls_N (1.18 N.m)": round(1.18 / (R_TIP / 1000), 1),
}
out["r_joint_rad"] = {"off (vendor default 500)": Q_OFF, "on": Q_ON, "never_above": Q_MAX, "lowest_checked": Q_LO}
out["r_joint_pulses (500 = 0 rad; the turning sense is set when the horn is put on)"] = \
    {k: round(500 + v / RPT) for k, v in (("off", Q_OFF), ("on", Q_ON), ("max", Q_MAX), ("lowest", Q_LO))}

files = {}
files["v18_body"] = write_stl(body, HERE / "v18_body.stl", "ROSpider laser EE v18 body, gripper_link frame, mm")
files["v18_cover"] = write_stl(cover, HERE / "v18_cover.stl", "ROSpider laser EE v18 cover, gripper_link frame, mm")
files["v18_jaw"] = write_stl(at(jaw + nub, Q_OFF), HERE / "v18_jaw.stl", "ROSpider laser EE v18 jaw (arm A + bar + flat press face) at OFF, mm")
files["v18_arm_b"] = write_stl(at(arm_B, Q_OFF), HERE / "v18_arm_b.stl", "ROSpider laser EE v18 jaw arm B at OFF, gripper_link frame, mm")
files["v18_bush"] = write_stl(bush, HERE / "v18_bush.stl", "ROSpider laser EE v18 pivot bush, mm")
files["v18_bracket"] = write_stl(bracket, HERE / "v18_bracket.stl", "ROSpider laser EE v18 bracket (irc clamp ring + spine), mm")
files["v18_assembly"] = write_stl(body + cover + at(jaw + nub, Q_ON) + at(arm_B, Q_ON) + bush + bracket, HERE / "v18_assembly.stl", "ROSpider laser EE v18 at ON, mm")
files["irc_clamp_ring"] = {"file": RING_STL.name, "volume_cm3": round(ring.volume() / 1000, 2), "from": "irc2026 hardware/end_effector/03_bracket_v6_print.stl, cut, not changed"}
out["files (gripper_link frame; turn them onto a flat face in the slicer)"] = files

# robot parts near the tool (gripper_link frame)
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




def robot_at(q5):
    parts = []
    for name in ("link2", "link3", "link4", "link5", "camera_connect_link", "depth_cam_link"):
        sol, _ = LINK_SOLIDS[name]
        Tl = np.linalg.inv(T_arm("gripper_link", q5)) @ T_arm(name, q5)
        parts.append(sol.transform(Tl[:3, :4]))
    m = parts[0]
    for x in parts[1:]:
        m = m + x
    return m


LINK_SOLIDS = {n: link_solid(n) for n in ("link2", "link3", "link4", "link5", "camera_connect_link", "depth_cam_link")}
ROBOT0 = robot_at(0.0)

# cable: plug in the rear connector (7 mm past it, through the -y wall), then the cable bends down outside the wall
cable_near = cable ^ box((-100, 100), (-100, 100), (-2.0, 200))           # the part of the cable on the tool (behind z -2 it goes to link4)
out["1_cable"] = {"plug_window_in_the_-y_wall_mm": [[round(v, 1) for v in w] for w in PLUG_WIN], "envelope_mm": CABLE_W,
                  "leaves_the_tool_at (x, y) mm": [round(sum(CX_UNDER) / 2, 1), round(sum(CY) / 2, 1)],
                  "radius_from_the_roll_axis_mm": round(float(np.hypot(sum(CX_UNDER) / 2, sum(CY) / 2)), 1),
                  "slack_for_joint5_-1.7..+1.8_rad_mm (arc at that radius)": round(float(np.hypot(sum(CX_UNDER) / 2, sum(CY) / 2)) * 3.5, 0),
                  "length_plug_to_the_back_plate_mm": round((CB[0][1] - 7.0 - sum(CY) / 2) * -1 + (sum(CX_UNDER) / 2 - sum(PX) / 2) + zc, 0)}

# 1. moving parts over the range
qs = sorted(set(np.round(np.arange(Q_LO, Q_MAX + 1e-6, 0.02), 3).tolist() + [Q_OFF, Q_ON, Q_MAX]))
static = {"body": body, "cover": cover, "bush": bush, "bracket": bracket, "servo case + connectors": servo_case + insert + conns[0] + conns[1],
          "servo horn": horn, "plug + cable": cable}
rng = {}
for q in qs:
    for mname, m in (("jaw (arm A + bar)", at(jaw, q)), ("arm B", at(arm_B, q)),
                     ("press nub (47)", at(press, q))):
        for sname, st in list(static.items()) + [("pointer (clip +y)", pointer_p), ("pointer (clip -y)", pointer_m)]:
            if mname.startswith("press nub") and sname.startswith("pointer"):
                continue                       # pressing the button is checked below
            k_ = f"{mname} vs {sname}"
            rng[k_] = max(rng.get(k_, 0.0), ov(m, st))
out["1_overlap_mm3_over_the_range Q_LO..Q_MAX (0 = clear)"] = {k_: v for k_, v in sorted(rng.items())}
out["1_arm_A_on_the_horn_disc (faces touch; 0 = the seat fits)"] = ov(jaw, horn)
out["1_arm_B_vs_bar (faces touch, 0)"] = ov(arm_B, jaw)
out["1_press_head_past_button_top_mm at OFF +- half a spline step (- = not pressing)"] = {
    f"{q:+.2f}": round(float(LASER_D / 2 + BTN_H - tf(TIP[None, :], jaw_T(q))[0][0]), 2) for q in (Q_OFF - SPLINE, Q_OFF, Q_OFF + SPLINE)}
nubv = {}
for ff, nb in NUBS.items():
    worst = 0.0
    for q in qs:
        nq = at(nb, q)
        worst = max(worst, ov(nq, body + cover + bush + bracket + servo_case + insert + horn + cable))
    off_gap = max(ov(at(nb, q), pointer_p + pointer_m) for q in (Q_LO, Q_OFF, Q_OFF + SPLINE))
    pz = pointer - cyl("x", (0, 0, Z_FRONT - ff), BTN_R, (0.0, 20.0))       # pointer body without the button's circle
    body_hit = max(ov(at(nb, q), pz) for q in (Q_ON, Q_MAX))
    nubv[f"{ff:g} mm from the front"] = {"vs fixed parts over the range": worst, "vs pointer at OFF and below (0)": off_gap,
                            "outside the button's 4 mm circle at ON / MAX (0 = presses only the button)": body_hit}
out["1_flat_face_for_button_at (mm3)"] = nubv
out["1_fixed_parts_overlap_mm3 (0 = clear)"] = {
    "body vs servo (real mesh)": ov(body, servo), "cover vs servo": ov(cover, servo), "body vs cover": ov(body, cover),
    "body vs bracket": ov(body, bracket), "bush vs body": ov(bush, body), "plug + cable vs body": ov(cable, body), "plug + cable vs cover": ov(cable, cover),
    "bracket vs pointer (clip +y / -y)": [ov(bracket, pointer_p), ov(bracket, pointer_m)],
    "body+cover vs pointer (clip +y / -y)": [ov(body + cover, pointer_p), ov(body + cover, pointer_m)],
}
out["1_servo_real_mm"] = {"case_x": [round(v, 1) for v in S_X], "case_y": [round(v, 1) for v in S_Y], "case_z": [round(v, 1) for v in S_Z],
                          "shaft": [round(float(v), 2) for v in SHAFT], "horn_r": round(HORN_R, 2), "horn_top_y": round(HORN_TOP, 2),
                          "connectors (rear, front)": [[round(v, 1) for v in c] for c in CB]}
out["1_gaps_mm"] = {"pointer bottom to cradle": CRADLE_GAP, "pointer top to spine": round(-LASER_D / 2 - SPINE_X[1], 2),
                    "cover to arm A skirt": round(A_Y[0] - Y_COV[1], 2),
                    "arm B to -y wall": round(Y_WALL[0] - B_Y[1], 2), "servo case all round": FIT}

# 2. assembly with whole tools: a screwdriver = shaft + handle along the screw axis from the screw head out
asm = {}


def along(p, d, r, s0, s1, seg=32):
    d = np.asarray(d, float); d = d / np.linalg.norm(d)
    zz = np.array([0.0, 0.0, 1.0]); v = np.cross(zz, d); c = float(zz @ d)
    if np.linalg.norm(v) < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx / (1 + c)
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(p, float) + d * s0
    return Manifold.cylinder(s1 - s0, r, r, seg).transform(M[:3, :4])


TOOLS = {"M2 driver (shaft 3 x 60, handle 22 x 90)": (1.5, 60.0, 11.0, 90.0), "M3 driver (shaft 5 x 75, handle 26 x 100)": (2.5, 75.0, 13.0, 100.0),
         "fingers / tweezers (8 x 40)": (4.0, 40.0, 4.0, 0.1)}


def driver(p, d, kind):
    r, L, R, LH = TOOLS[kind]
    return along(p, d, r, 0.2, L) + along(p, d, R, L, L + LH)


def path(m, vec, steps, others):
    vec = np.asarray(vec, float)
    return max(ov(m.translate((vec * s_).tolist()), others) for s_ in np.linspace(0, 1, steps))


M2, M3, FING = list(TOOLS)
# --- on the bench
asm["B1 servo (real mesh) into the body from +y"] = path(servo, (0, 45, 0), 46, body)
asm["B2 plug into the rear connector through the -y wall window, along +y"] = path(cable, (0, -40, 0), 41, body + servo)
asm["B3 cover over the horn along -y"] = path(cover, (0, 40, 0), 41, body + servo + cable)
asm["B3 cover screws, flat head, top 2 x M3 x 6, bottom 2 x M3 x 8: " + M3] = max(ov(driver((x, Y_COV[1], z), (0, 1, 0), M3), body + cover + servo + cable) for x, z in COVER_SCREWS)
# the screw's tip (head flush with the cover's face) must stay in its pilot, and the pilot in the boss
tips = {}
for (x, z) in COVER_SCREWS:
    k = "top" if x < 10 else "bottom"
    tip_y = Y_COV[1] - CS_LEN[k]
    shank = cyl("y", (x, 0, z), 1.5, (tip_y, Y_COV[0]), 32)                 # the screw's thread envelope in the body
    pilot = cyl("y", (x, 0, z), 1.25, (Y_COV[0] - CS_PILOT[k], Y_COV[0] + 1.0), 32)
    outside = shank - body - pilot                                        # thread envelope not in plastic (0 = all bites)
    tips[f"{k} x {x:.1f} z {z:.1f}"] = {"tip before the pilot's end [mm] (> 0)": round(tip_y - (Y_COV[0] - CS_PILOT[k]), 2),
                                         "thread envelope outside the plastic [mm3] (0)": round(outside.volume(), 2)}
asm["B3 cover screw tips and thread envelope"] = tips
st3 = body + cover + servo + cable
asm["B4 horn back on the spline (tooth nearest the jaw's OFF angle) + centre screw: " + M2] = ov(driver((SHAFT[0], HORN_TOP + HORN_SCREW[1], SHAFT[2]), (0, 1, 0), M2), st3)
jaw_off = at(jaw, Q_OFF)
B_off = at(arm_B, Q_OFF)
st4 = st3
asm["B5 jaw (arm A + bar) from the front, 3.6 mm off to +y, along -z"] = path(jaw_off.translate([0, SHIFT, 0]), (0, 0, 80), 81, st4)
asm["B5 then -y 3.6 mm: arm A sits on the horn disc"] = path(jaw_off, (0, SHIFT, 0), 20, st4)
asm["B5 4 x M2 x 6 through arm A into the disc: " + M2] = max(ov(driver(tf(np.array([[SHAFT[0] + dx, A_Y[1], SHAFT[2] + dz]]), jaw_T(Q_OFF))[0], (0, 1, 0), M2), st4 + jaw_off)
                                                             for dx, dz in A_HOLES)
asm["B6 arm B with the bush, along +y from 40 mm out"] = path(B_off + bush, (0, -40, 0), 41, st4 + jaw_off)
asm["B6 pivot M2 x 12 + washer into the servo's brass insert (also holds the servo): " + M2] = ov(driver((SHAFT[0], B_Y[0] - 2.9, SHAFT[2]), (0, -1, 0), M2), st4 + jaw_off + B_off + bush)
asm["B6 arm B to bar, 2 x M3 x 10: " + M3] = max(ov(driver(tf(np.array([[x, B_Y[0] - 3.0, z]]), jaw_T(Q_OFF))[0], (0, -1, 0), M3), st4 + jaw_off + B_off + bush)
                                                for x, z in B_SCREWS)
press_off = at(press, Q_OFF)
st6 = st4 + jaw_off + B_off + bush
asm["B8 pointer into the bracket from behind (clip +y / -y), bracket alone"] = [
    path(pp.translate([0, 0, -(RING_Z[0] - Z_TAIL) - 2 * LASER_L]), (0, 0, (RING_Z[0] - Z_TAIL) + 2 * LASER_L), 140, bracket) for pp in (pointer_p, pointer_m)]
ear_z = [Z_FRONT - LIP_IN + 4.0, Z_FRONT - LIP_IN + 16.0]
asm["B8 irc ring ear screws, both sides: " + M3] = max(ov(driver((16.0, sg * 7.5, z), (0, sg, 0), M3), bracket + pointer_p) for z in ear_z for sg in (1, -1))
sub = st6 + press_off
# v16: the 2 nuts go into the pockets in the -y cheek's inner face, before the bracket: in from the channel's
# open front along -z next to the -y cheek, then sideways (-y) into the pocket
NUTS_IN = Manifold()
for x, z in BOLTS:
    NUTS_IN += hexprism("y", (x, 0, z), (-CH_IN_Y - NUT_DEPTH + 0.15, -CH_IN_Y - NUT_DEPTH + 2.55), 5.5)
NUT_PATHS = []
for x, z in BOLTS:
    n_ch = hexprism("y", (x, 0, z), (-CH_IN_Y + 0.1, -CH_IN_Y + 2.5), 5.5)          # in the channel, against the cheek
    NUT_PATHS.append(max(path(n_ch.translate([0, 0, CH_Z[1] + 8.0 - z]), (0, 0, z - CH_Z[1] - 8.0), 60, sub),
                         path(n_ch, (0, -NUT_DEPTH + 0.15, 0), 20, sub)))
asm["B7 2 M3 nuts into the -y cheek's inner pockets: along the channel from its front, then sideways (0 = clear)"] = max(NUT_PATHS)
asm["B7 the bracket's spine slides in over the seated nuts (0 = clear)"] = path(bracket.translate([0, 0, 60]), (0, 0, -60), 121, sub + NUTS_IN)
# --- on the robot (wrist roll joint5 at 0; other angles tried when blocked)
asm["R1 body unit onto the wrist disc along -z (lip over the disc; last 0.2 mm = contact)"] = path(sub.translate([0, 0, 30]), (0, 0, -29.8), 31, ROBOT0)   # stops 0.2 short: the plate sits on the disc
asm["R1 cable on the tool vs the robot (z > -2)"] = ov(cable_near, ROBOT0)
asm["B2 cable-tie lug: tie through the slot round the cable, cutters/fingers from -y: " + FING] = ov(driver(((TIE[0][0] + TIE[0][1]) / 2, CY[0], zc), (0, -1, 0), FING), body + servo + cable)
asm["R2 3 x M2 x 6 into the wrist disc: " + M2] = max(ov(driver((x, y, 4.5), (0, 0, 1), M2), sub + ROBOT0) for x, y in WRIST_SCREWS)
loaded = bracket + pointer_p
asm["R3 bracket with the pointer along -z from 60 mm ahead, jaw at OFF"] = path(loaded.translate([0, 0, 60]), (0, 0, -60), 121, sub + ROBOT0)
asm["R3 same with the clip on -y"] = path((bracket + pointer_m).translate([0, 0, 60]), (0, 0, -60), 121, sub + ROBOT0)
asm["R3 spine in the channel at its place (0 = slides)"] = ov(bracket, body)
blt = {}
for q5 in (0.0, 0.5, -0.5, 1.0, -1.0):
    rb_ = ROBOT0 if q5 == 0.0 else robot_at(q5)
    blt[f"{q5:+.1f}"] = [max(ov(driver((x, CH_IN_Y + CH_T + 3.0, z), (0, 1, 0), M3), sub + NUTS_IN + loaded + rb_) for x, z in BOLTS)]
    if q5 == 0.0 and max(blt[f"{q5:+.1f}"]) == 0:
        break
asm["R3 2 bolts M3 x 16 (" + M3 + ") from +y into the nuts in the -y cheek, by wrist roll q5"] = blt
# the bolt: shank from under the head (+y face) over BOLT_L; it must pass the nut (nut on the spine's face) and end inside the -y cheek
y_head = CH_IN_Y + CH_T
y_end = y_head - BOLT_L
y_nut_far = -4.5 - 2.4                       # nut pulled onto the spine (spine face at -4.5)
asm["R3 M3 x 16 end: past the nut's far face / short of the -y outer face (both > 0) [mm]"] = [
    round(y_nut_far - y_end, 2), round(y_end + (CH_IN_Y + CH_T_N), 2)]
asm["charging = R3 backwards"] = "same paths"
out["2_assembly_overlap_mm3 (0 = the step can be done; tools include the handle)"] = asm

tool = body + cover + bush + bracket + servo + cable + jaw_off + B_off + press_off + pointer_p
# 3. wrist roll: everything against link4 and the camera over joint5
roll = {}
for name in ("link4", "camera_connect_link", "depth_cam_link"):        # link5 = the disc the body is bolted to
    sol, kind = LINK_SOLIDS[name]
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
"pointer": (30.0, np.array([0.0, 0.0, (Z_TAIL + Z_FRONT) / 2])),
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
# rough strength: the press reaction at a servo stall goes pointer -> ring -> spine -> 2 bolts in the channel -> back plate
F = 1.18 / (R_TIP / 1000)
L_sp = (Z_BTN - (BP_UP + 6.0)) / 1000
b_, h_ = 9.0, SPINE_X[1] - SPINE_X[0]
L_sp = (Z_BTN - CH_Z[1]) / 1000
out["4_spine_bending_at_the_channel_mouth_at_a_stall_MPa (PLA ~50, layers ~20-30)"] = round(F * L_sp / (b_ * h_ ** 2 / 6) * 1000, 1)
Fb = F * (Z_BTN - (BOLTS[0][1] + BOLTS[1][1]) / 2) / (BOLTS[1][1] - BOLTS[0][1])
out["4_bracket_bolt_load_at_a_stall_N (M3 double shear; spine bearing 3 x 9 mm)"] = {"per bolt": round(Fb, 0), "bearing_MPa": round(Fb / (3.0 * 9.0), 1)}

# 5. fasteners and holes
out["5_fasteners"] = [
    {"where": "body -> link5 horn disc", "what": "3 x M2 x 6 (into the disc's 14 mm circle holes; 4th hole unused)", "hole": "2.8 through 2.5 mm, counterbore 4.8 from the front, 2.0 mm wall round it (v18)",
     "access": "hex key from the front, before the bracket", "unknown": "screw size and thread of the disc holes (mesh: about 1.6 mm)"},
    {"where": "body centring lip", "what": "-", "hole": f"ring {2 * (HORN5_R + LIP_CLEAR):.1f} inside, 1.5 deep, round the disc (v17: radial 0.4, was 0.25)", "access": "-", "unknown": "the disc's real diameter (mesh 19.0)"},
    {"where": "cover -> body", "what": "4 flat head self-tapping: top 2 x M3 x 6, bottom 2 x M3 x 8 (v16)", "hole": "3.4 in the cover; pilot dia 2.5 in the bosses, top 4.5 deep, bottom 6.0 deep", "access": "driver from +y, before the jaw", "unknown": "-"},
    {"where": "arm A -> servo horn disc", "what": "4 x M2 x 6 (disc holes dia 2.4 on a 14 mm circle, mesh)", "hole": "2.8 (v18) + counterbore 4.4 x 2 in arm A; skirt 1.2 deep round the disc",
     "access": "M2 driver from +y", "unknown": "the disc holes' thread (M2?), spline teeth (about 25)"},
    {"where": "horn disc -> spline", "what": "the horn's centre screw (as now)", "hole": "-", "access": "M2 driver from +y before the jaw (arm A has a 6.8 hole over it)", "unknown": "-"},
    {"where": "jaw arm B pivot = servo mount", "what": "M2 x 12 (not longer: the insert is about 4.1 deep; 9.9 to its face) + washer through the bush (5.0 x 5.4, B turns on it) and the -y wall into the servo's brass insert on its axis; mild thread locker", "hole": "2.8 through the wall (v18), arm B 5.4",
     "access": "driver from -y", "unknown": "-"},
    {"where": "arm B -> bar end", "what": "2 x M3 x 10 self-tapping", "hole": "3.4 in arm B, pilot 2.5 x 8 in the bar", "access": "driver from -y", "unknown": "-"},
    {"where": "press nub", "what": "printed on the jaw (no screw)", "hole": "-", "access": "-", "unknown": "button place (pick the jaw file), button travel (set by the ON pulses)"},
    {"where": "irc clamp ring", "what": "2 x M3 + nuts in the irc ears (unchanged)", "hole": "irc", "access": "driver along y from either side", "unknown": "-"},
    {"where": "bracket spine -> body channel", "what": "2 x M3 x 16 + 2 M3 nuts", "hole": "3.4 through the +y cheek, the spine and the 5.0 mm -y cheek; hex pocket 5.8 x 2.7 in the -y cheek's inner face",
     "access": "nuts pushed into the inner pockets before the bracket; driver from +y", "unknown": "-"},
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


scene = np.concatenate([tris_of(m) for m in (body, cover, jaw_off, B_off, bracket, pointer_p, servo, press_off)])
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
cv2.imwrite(str(HERE / "v18_camera.png"), img)
(HERE / "v18_parts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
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
           (at(jaw, Q_OFF), COL["jaw"], 0.25), (B_off, COL["jaw"], 0.15), (at(press, Q_OFF), COL["press"], 0.5)],
     "side, OFF (vendor default 500): the press face is %.1f mm under the button" % (-out["press"]["head_top_past_button_top_mm (+ = pressing)"][f"{Q_OFF:.3f}"]))
ax2 = fig.add_subplot(2, 2, 2)
side(ax2, [(body, COL["body"], 0.35), (servo, COL["servo"], 0.45), (bracket, COL["bracket"], 0.5), (pointer_p, COL["pointer"], 0.85),
           (jaw, COL["jaw"], 0.25), (arm_B, COL["jaw"], 0.15), (press, COL["press"], 0.6)],
     "side, ON (q = %.2f rad): the flat face, level with the pointer, presses the button %.1f mm" % (Q_ON, PRESS))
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
ax4.set_xlabel("z forward"); ax4.set_ylabel("y"); ax4.set_zlabel("up"); ax4.set_title("from below, the horn side (+y)", fontsize=9)
fig.suptitle("Laser end effector v18 (irc2026 body + U jaw + clamp, turned over: the jaw presses from below)", fontsize=12)
fig.savefig(HERE / "v18_preview.png", dpi=100, bbox_inches="tight", facecolor="white")

print("wrote", HERE / "v18_preview.png")

