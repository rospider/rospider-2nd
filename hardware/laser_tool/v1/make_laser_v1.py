#!/usr/bin/env python3
"""Laser holder v1 as printable parts (the layout of draw_v1.py, sized from check_v1.py).

  v1_bracket.stl   saddle over the gripper servo's case + neck + rib + tube for the pointer
  v1_pusher.stl    clip on the servo's crank (r_link) + post + arm with the M3 adjusting screw
  v1_assembly.stl  both, where they sit on the gripper at the ON angle (gripper_link frame, mm):
                   lay it over the URDF meshes to look; do not print this one
  v1_preview.png, v1_parts.json

The two part files are already turned for printing (see README). Run (Isaac container's Python,
needs manifold3d from data/pydeps):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v1/make_laser_v1.py'

Every size of the gripper here is read from the vendor's meshes, not from the real gripper:
  servo case   x 12..28.7 (top face), y -13.0..23.5, z 16.7..48.9
  crank bar    3.0 thick, 10.0 wide, free of the other links from 14 to 21 mm from its axis
Nothing has been printed or fitted. The pointer is the nominal 13 x 90 mm one (irc2026).
"""
import contextlib
import io
import json
import struct
from pathlib import Path

import numpy as np
from manifold3d import Manifold

HERE = Path(__file__).resolve().parent
src = (HERE / "draw_v1.py").read_text().split("# ---- the drawing")[0].replace("print(json.dumps(num, indent=1))", "")
src = src.replace('(HERE / "v1_numbers.json").write_text(json.dumps(num, indent=1))', "")
G = {"__file__": str(HERE / "draw_v1.py"), "__name__": "draw_v1"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "draw_v1.py", "exec"), G)
placed, T_link, PALM, CHAIN = G["placed"], G["T_link"], G["PALM"], G["CHAIN"]
Q_ON, Q_OFF, AXIS_X, TAIL_Z, LASER_D, LASER_L, PRESS = (G[k] for k in ("Q_ON", "Q_OFF", "AXIS_X", "TAIL_Z", "LASER_D", "LASER_L", "PRESS"))

# ---- from the meshes
SERVO_X1, SERVO_Y, SERVO_Z1 = 28.7, (-13.0, 23.5), 48.9
BAR_T, BAR_W = 3.0, 10.0
# ---- choices
FIT = 0.3                      # per side around the servo case
BAR_FIT = 0.1                  # per side around the crank bar (the clamp screw takes up the rest)
BORE, TUBE_WALL, TUBE_Z1 = 14.0, 2.4, 96.0
WIN_Z = (56.0, 74.0)           # window in the tube for the adjusting screw (button assumed 59..69)
CLIP_Z = (14.0, 21.0)          # along the crank bar, from its axis
CRADLE_Z1 = 32.0               # the cradle under the bar reaches this far (the bar's end is at 35, rounded from 32)
POST_Y = (-15.0, -BAR_W / 2 - BAR_FIT)     # crank frame: outside the bar
ARM_TOP = 17.0                 # gripper x of the pusher's top; the arm is 6 thick below it
TAP, CLEAR = 1.4, 1.7          # radius of a hole an M3 screw cuts its own thread in / passes through
SEG = 96


def box(x, y, z):
    return Manifold.cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]).translate([x[0], y[0], z[0]])


def cyl(axis, c, r, span, seg=48):
    """Cylinder along x, y or z through the point c (the coordinate on the axis is ignored), over span."""
    m = Manifold.cylinder(span[1] - span[0], r, r, seg)
    if axis == "x":
        return m.rotate([0.0, 90.0, 0.0]).translate([span[0], c[1], c[2]])
    if axis == "y":
        return m.rotate([-90.0, 0.0, 0.0]).translate([c[0], span[0], c[2]])
    return m.translate([c[0], c[1], span[0]])


def moved(m, T):
    return m.transform(np.asarray(T, float)[:3, :4])


# ---- bracket (gripper_link frame)
r_in, r_out = BORE / 2, BORE / 2 + TUBE_WALL
top = SERVO_X1 + FIT
y0, y1 = SERVO_Y[0] - FIT, SERVO_Y[1] + FIT
NECK_Z = (SERVO_Z1 + FIT, SERVO_Z1 + FIT + 5.0)
B_BOXES = [
    ((top, top + 3.0), (y0 - 4.0, y1 + 4.0), (20.0, NECK_Z[0])),          # plate on the servo's top face
    ((20.0, top + 3.0), (y0 - 4.0, y0), (20.0, NECK_Z[0])),               # lip on the -y side
    ((20.0, top + 3.0), (y1, y1 + 4.0), (20.0, NECK_Z[0])),               # lip on the +y side, with the two clamp screws
    ((AXIS_X, top + 3.0), (-10.0, 10.0), NECK_Z),                        # neck down the servo's front face, 20 x 5
    ((AXIS_X + r_in + 1.0, top + 3.0), (-3.0, 3.0), (NECK_Z[0], 80.0)),   # rib along the top of the tube
]
bracket = Manifold()
for b in B_BOXES:
    bracket += box(*b)
bracket += cyl("z", (AXIS_X, 0.0), r_out, (52.0, TUBE_Z1), SEG)
bracket -= cyl("z", (AXIS_X, 0.0), r_in, (TAIL_Z, TUBE_Z1 + 1), SEG)       # the pointer's seat: its tail rests at z = 54
bracket -= cyl("z", (AXIS_X, 0.0), 3.0, (NECK_Z[0] - 1, TAIL_Z + 1))       # push the pointer out from behind
bracket -= box((AXIS_X - 4.5, AXIS_X + 4.5), (-r_out - 1, -2.0), WIN_Z)     # window toward the pusher
bracket -= cyl("y", (AXIS_X, 0, 86.0), TAP, (-r_out - 1, -r_in + 1))         # M3 holds the pointer against the +y wall
for z in (28.0, 42.0):
    bracket -= cyl("y", (24.5, 0, z), TAP, (y1 - 1, y1 + 5))                # M3 x 8 clamp screws onto the servo's side

# ---- pusher (crank frame: x = thickness of the bar from its lower face, y across the bar, z along it from the axis)
T_ON = T_link("r_link", Q_ON)
tip_g = np.array([AXIS_X, -LASER_D / 2 + PRESS, TAIL_Z + 10.0])              # where the screw's tip is at ON
xt, yt, zt = (np.linalg.inv(T_ON) @ np.append(tip_g, 1.0))[:3]
x_arm = (ARM_TOP - 6.0 - T_ON[0, 3], ARM_TOP - T_ON[0, 3])
boss_y = yt - 5.5                                                           # the arm ends here; the screw sticks out 5.5
P_BOXES = [
    ((-5.2, x_arm[1]), POST_Y, CLIP_Z),                                      # spine of the clip and the post
    ((-5.2, -BAR_FIT), (POST_Y[0], BAR_W / 2), CLIP_Z),                      # lower jaw, 5.1 thick (it carries the load)
    ((BAR_T + BAR_FIT, BAR_T + 1.6), (POST_Y[1] - 0.1, 2.0), CLIP_Z),        # upper jaw, thin: the palm passes 0.5 mm above it
    # cradle under the bar, ahead of the clip (added 12/01: 7 mm of clip alone would rock). Nothing passes below the
    # bar; beside it the pad link comes down to 1.4 above the bar's lower face, so the two side walls stop at 0.9.
    ((-5.2, -BAR_FIT), (POST_Y[1], BAR_W / 2 + BAR_FIT), (CLIP_Z[1], CRADLE_Z1)),
    ((-5.2, 0.9), (POST_Y[1] - 2.4, POST_Y[1]), (CLIP_Z[1], CRADLE_Z1)),      # wall along the bar's outer edge
    ((-5.2, 0.9), (BAR_W / 2 + BAR_FIT, BAR_W / 2 + BAR_FIT + 1.8), (24.5, CRADLE_Z1)),   # wall along its inner edge (the inner link is 1.2 mm further in)
    (x_arm, POST_Y, (CLIP_Z[0], zt + 4.0)),                                  # along the bar, at the pointer's height
    (x_arm, (POST_Y[0], boss_y), (zt - 4.0, zt + 4.0)),                      # across to the pointer
]
pusher = Manifold()
for b in P_BOXES:
    pusher += box(*b)
pusher -= cyl("x", (0, 0.5, sum(CLIP_Z) / 2), TAP, (-6.0, 0.5))               # M3 x 6 from below clamps the bar
pusher -= cyl("y", (xt, 0, zt), CLEAR, (POST_Y[0] - 1, boss_y - 8.0))
pusher -= cyl("y", (xt, 0, zt), TAP, (boss_y - 8.5, boss_y + 1))              # the adjusting screw cuts its thread in the last 8 mm


def write_stl(m, path):
    mesh = m.to_mesh()
    v, t = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32), np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as f:
        f.write(b"ROSpider laser holder v1, mm".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        for nn, tt in zip(n, tri):
            f.write(struct.pack("<12fH", *nn, *tt.reshape(-1), 0))
    lo, hi = v.min(0), v.max(0)
    return {"file": path.name, "triangles": int(len(tri)), "volume_cm3": round(float(m.volume()) / 1000, 2),
            "size_mm": [round(float(x), 1) for x in hi - lo], "bodies": len(m.decompose())}


def on_bed(m):
    lo = np.asarray(m.to_mesh().vert_properties)[:, :3].min(0)
    return m.translate([-float(lo[0]), -float(lo[1]), -float(lo[2])])


out = {"frame": "gripper_link, mm, r_joint at ON" }
# printing: bracket with the plate's outer face on the bed (x down); pusher with the crank bar's axis up (layers run along the post and the jaws)
out["v1_bracket"] = write_stl(on_bed(bracket.rotate([0.0, 90.0, 0.0])), HERE / "v1_bracket.stl")
out["v1_pusher"] = write_stl(on_bed(pusher), HERE / "v1_pusher.stl")
pusher_g = moved(pusher, T_ON)
out["v1_assembly"] = write_stl(bracket + pusher_g, HERE / "v1_assembly.stl")


# ---- checks: every other part against the pusher over the gripper's whole range, and against the bracket
def dense(tris, n=3):
    w = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
    return np.einsum("kw,twd->tkd", w, tris).reshape(-1, 3)


def depth_in_boxes(P, boxes):
    """How far inside the nearest box each point is (negative = outside by that much), the largest over the boxes."""
    d = np.full(len(P), -1e9)
    for b in boxes:
        lo, hi = np.array([v[0] for v in b]), np.array([v[1] for v in b])
        d = np.maximum(d, np.minimum(P - lo, hi - P).min(1))
    return d


def tris_of(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]


qs = np.arange(-0.66, 0.751, 0.02)
gap_pusher = {}
for q in qs:
    Ti = np.linalg.inv(T_link("r_link", q))
    things = {"palm_and_servo": PALM, "bracket": tris_of(bracket)}
    things.update({ln: placed(ln, q) for ln in CHAIN if ln != "r_link"})
    for name, tr in things.items():
        P = dense(tr) @ Ti[:3, :3].T + Ti[:3, 3]
        g = float(-depth_in_boxes(P, P_BOXES).max())
        if name == "bracket" and q < Q_ON - 0.001:
            continue                                   # past ON the screw's boss goes into the window on purpose
        if g < gap_pusher.get(name, (1e9, 0))[0]:
            gap_pusher[name] = (round(g, 1), round(float(q), 2))
out["pusher_gap_mm (smallest over the range, and the gripper angle there; negative = overlap)"] = gap_pusher
vol = {}
for q in (Q_ON, Q_OFF, 0.0, 0.75):
    vol[f"{q:+.2f}"] = round(float((bracket ^ moved(pusher, T_link("r_link", q))).volume()), 2)
out["pusher_bracket_overlap_mm3"] = vol
gap_bracket = {}
for q in qs:
    for ln in CHAIN:
        P = dense(placed(ln, q))
        d = depth_in_boxes(P, B_BOXES)
        rr = np.hypot(P[:, 0] - AXIS_X, P[:, 1])
        inside_tube = np.where((P[:, 2] > 52) & (P[:, 2] < TUBE_Z1), r_out - rr, -1e9)
        g = float(-np.maximum(d, inside_tube).max())
        if g < gap_bracket.get(ln, (1e9, 0))[0]:
            gap_bracket[ln] = (round(g, 1), round(float(q), 2))
P = dense(PALM)
d = depth_in_boxes(P, B_BOXES)
gap_bracket["palm_and_servo (the saddle touches it on purpose: fit %.1f)" % FIT] = (round(float(-d.max()), 1), 0)
out["bracket_gap_mm"] = gap_bracket

# ---- strength of the clip (hand formulas, as check_v1.py)
F_BTN, F_STALL = 5.0, 1180.0 / float(np.hypot(yt, zt))
lev = float(xt)                                                    # the screw above the bar's lower face
jaw_t, jaw_w = 5.1, CLIP_Z[1] - CLIP_Z[0]
st = {}
for ln, Fn in (("button 5 N", F_BTN), ("servo stall %.0f N" % F_STALL, F_STALL)):
    M = Fn * lev
    jaw = M / BAR_W * BAR_W / (jaw_w * jaw_t ** 2 / 6)              # the couple across the bar's width, at the jaw's root
    k = 1 / 3 * (1 - 0.63 * BAR_T / BAR_W)
    st[ln] = {"moment_on_the_crank_Nmm": round(M), "lower_jaw_MPa": round(jaw, 1), "crank_bar_shear_MPa": round(M / (k * BAR_W * BAR_T ** 2), 1),
              "screw_backs_off_mm_if_the_crank_is_plastic (G 1000 MPa, 16 mm of bar)": round(M * 16.0 / (1000.0 * k * BAR_W * BAR_T ** 3) * lev, 2)}
out["clip_strength"] = st
out["screw"] = {"tip_in_crank_frame": [round(float(v), 1) for v in (xt, yt, zt)], "arm_end_to_tip_mm": 5.5,
                "hole_length_mm": round(float(boss_y - POST_Y[0]), 1)}
(HERE / "v1_parts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- preview
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

fig = plt.figure(figsize=(17, 8.5))
ptr = cyl("z", (AXIS_X, 0.0), LASER_D / 2, (TAIL_Z, TAIL_Z + LASER_L), 32)
for i, (el, az, ttl) in enumerate(((22, -62, "from the servo side, right finger in front"), (28, 118, "from the other side"), (88, -90, "from the servo side, straight down"))):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    grip = np.concatenate([PALM] + [placed(ln, Q_ON) for ln in CHAIN])
    for tr, col, a in ((grip[:: max(1, len(grip) // 9000)], "#b9bdc4", 0.35), (tris_of(ptr), "#f4e04d", 0.9),
                       (tris_of(bracket), "#e8792b", 0.95), (tris_of(pusher_g), "#2f6fb5", 0.95)):
        ax.add_collection3d(Poly3DCollection(tr[:, :, [1, 2, 0]], facecolor=col, edgecolor="none" if a < 0.5 else (0, 0, 0, 0.15), linewidths=0.2, alpha=a))
    ax.set_xlim(-45, 45); ax.set_ylim(10, 150); ax.set_zlim(-20, 50)
    ax.set_box_aspect((90, 140, 70)); ax.view_init(elev=el, azim=az)
    ax.set_xlabel("y"); ax.set_ylabel("z (tool)"); ax.set_zlabel("x (servo side)"); ax.set_title(ttl, fontsize=10)
fig.suptitle("Laser holder v1 at the ON angle: bracket (orange), pusher (blue), pointer (yellow), gripper meshes (grey)", fontsize=12)
fig.savefig(HERE / "v1_preview.png", dpi=110, bbox_inches="tight", facecolor="white")
print("wrote", HERE / "v1_preview.png")
