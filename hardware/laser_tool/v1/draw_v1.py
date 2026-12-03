#!/usr/bin/env python3
"""Concept drawing of laser holder v1: the pointer fixed to the gripper's body, switched by the
crank of the gripper's servo (the arm's last motor).

  bracket  sits on the gripper servo's case and carries the pointer in a tube, parallel to the tool
           axis, above the fingers. It does not move with the fingers.
  pusher   clipped to the servo's crank (r_link). Closing the gripper almost fully swings an
           adjusting screw onto the pointer's side button; opening by 0.1 rad lifts it off.

Run (ROS container, from the repository root):  python3 hardware/laser_tool/v1/draw_v1.py
Writes v1_drawing.png and v1_numbers.json next to this file. A drawing only: no STL yet.

Frame: the URDF's gripper_link, millimetres (z along the tool, y the closing direction, x toward
the servo). Gripper shapes are the vendor's meshes, not the real part; the pointer's size is the
nominal one from irc2026 (13 x 90 mm). The button's place (5-15 mm from the tail) is an assumption.
"""
import json
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src/rsp_arm"))
from rsp_arm.kinematics import _axis_rot, _rpy  # noqa: E402

MESH = str(ROOT / "third_party/hiwonder-rospider/src/simulations/rospider_description") + "/"
root = ET.parse(ROOT / "src/rsp_description/urdf/rospider.urdf").getroot()
links = {l.get("name"): l for l in root.findall("link")}
joints = {j.get("name"): j for j in root.findall("joint")}

# ---- the design's numbers
Q_ON, Q_OFF, Q_OPEN = -0.60, -0.50, 0.40   # r_joint [rad]; the pads touch at -0.66 (the joint's limit)
LASER_D, LASER_L = 13.0, 90.0
AXIS_X = 14.0                              # pointer axis above the tool axis (as v0: clears the fingers)
TAIL_Z = 54.0                              # pointer's tail; the servo's front face is at z = 50
BORE, TUBE_WALL = 14.0, 2.4
TUBE_Z = (52.0, 96.0)
BUTTON = (5.0, 15.0)                       # assumed: side button this far from the tail
PRESS = 0.8                                # screw tip past the pointer's surface at Q_ON (set with the screw)
PUSH_Z = TAIL_Z + 10.0                     # the screw meets the middle of the assumed button
POST_R = 27.0                              # the clip sits this far along the crank from its pivot
POST_OUT = 12.0                            # the post stands this far outside the crank's centre line: 6 mm met the pad link
SERVO = dict(x=(2.0, 28.7), y=(-26.5, 26.5), z=(15.0, 50.0))   # the servo's case on the meshes


def stl(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(float)            # (n, 3, 3)


def mesh_of(link):
    v = links[link].find("visual")
    o = v.find("origin")
    f = v.find("geometry/mesh").get("filename").replace("package://rospider_description/", MESH)
    R = _rpy(*[float(x) for x in o.get("rpy").split()])
    return stl(f) @ R.T + [float(x) for x in o.get("xyz").split()]


def T_of(jn, q):
    j = joints[jn]
    o = j.find("origin")
    T = np.eye(4)
    T[:3, :3] = _rpy(*[float(x) for x in o.get("rpy").split()])
    T[:3, 3] = [float(x) for x in o.get("xyz").split()]
    a = np.array([float(x) for x in j.find("axis").get("xyz").split()])
    R = np.eye(4)
    R[:3, :3] = _axis_rot(a / np.linalg.norm(a), q)
    return T @ R


MULT = {"r_joint": 1.0}
for jn in ("l_joint", "l_in_joint", "l_out_joint", "r_in_joint", "r_out_joint"):
    MULT[jn] = float(joints[jn].find("mimic").get("multiplier"))
CHAIN = {"r_link": ["r_joint"], "l_link": ["l_joint"], "r_in_link": ["r_in_joint"], "l_in_link": ["l_in_joint"],
         "r_out_link": ["r_in_joint", "r_out_joint"], "l_out_link": ["l_in_joint", "l_out_joint"]}


def T_link(ln, q):
    T = np.eye(4)
    for jn in CHAIN[ln]:
        T = T @ T_of(jn, q * MULT[jn])
    T[:3, 3] *= 1000.0
    return T


def placed(ln, q):
    T = T_link(ln, q)
    return mesh_of(ln) * 1000.0 @ T[:3, :3].T + T[:3, 3]


PALM = mesh_of("gripper_link") * 1000.0
PIVOT = np.array(T_link("r_link", 0.0)[:3, 3])          # the crank's axis (along x)


def with_crank(p_on, q):
    """A point fixed to the crank, given at Q_ON, at another gripper angle."""
    T = T_link("r_link", q) @ np.linalg.inv(T_link("r_link", Q_ON))
    return T[:3, :3] @ p_on + T[:3, 3]


# ---- the pusher at Q_ON: clip on the crank, post up to the pointer's height, arm in to the screw
crank = placed("r_link", Q_ON).reshape(-1, 3)
far = crank[np.argmax(np.hypot(crank[:, 1] - PIVOT[1], crank[:, 2] - PIVOT[2]))]
u = (far - PIVOT)[1:] / np.linalg.norm((far - PIVOT)[1:])
clip = np.array([crank[:, 0].max(), PIVOT[1] + POST_R * u[0], PIVOT[2] + POST_R * u[1]])
tip = np.array([AXIS_X, -(LASER_D / 2) + PRESS, PUSH_Z])            # the screw's tip
post_top = np.array([AXIS_X, clip[1] - POST_OUT, clip[2]])              # the post goes up outside the finger bars
elbow = np.array([AXIS_X, post_top[1], PUSH_Z])
PUSHER = [clip + [0, -POST_OUT, 0], post_top, elbow, tip]                # centre line at Q_ON


def pusher_at(q):
    return np.array([with_crank(p, q) for p in PUSHER])


def sample(poly, n=40):
    return np.concatenate([a + np.linspace(0, 1, n)[:, None] * (b - a) for a, b in zip(poly[:-1], poly[1:])])


# ---- numbers: travel, clearances
num = {"frame": "gripper_link, mm", "r_joint_on_rad": Q_ON, "r_joint_off_rad": Q_OFF,
       "laser_axis_x": AXIS_X, "laser_tail_z": TAIL_Z, "laser_exit_z": TAIL_Z + LASER_L,
       "laser_exit_z_in_link5": TAIL_Z + LASER_L + 3.5}
surf = -(LASER_D / 2)
for name, q in (("on", Q_ON), ("off", Q_OFF), ("open", Q_OPEN), ("limit_closed", -0.66), ("limit_open", 0.75)):
    t = with_crank(tip, q)
    num[f"screw_tip_{name}"] = [round(float(v), 1) for v in t]
num["screw_gap_to_pointer_at_off_mm"] = round(float(surf - with_crank(tip, Q_OFF)[1]), 2)
num["screw_past_surface_at_limit_closed_mm"] = round(float(with_crank(tip, -0.66)[1] - surf), 2)
num["screw_travel_per_0.01rad_mm"] = round(float(np.linalg.norm(with_crank(tip, Q_ON + 0.01) - tip)), 2)
pads = {}
for name, q in (("on", Q_ON), ("off", Q_OFF)):
    P = placed("r_out_link", q).reshape(-1, 3)
    pads[name] = round(float(-2 * P[P[:, 2] > P[:, 2].max() - 25][:, 1].max()), 1)
num["pad_gap_mm"] = pads
worst = 1e9
for q in np.arange(-0.66, 0.751, 0.01):                              # the post and arm against the servo's case
    S = sample(pusher_at(q))
    S = S[S[:, 0] > 4.0]                                             # the part above the fingers
    d = np.maximum.reduce([SERVO["x"][0] - S[:, 0], S[:, 0] - SERVO["x"][1], SERVO["y"][0] - S[:, 1],
                           S[:, 1] - SERVO["y"][1], SERVO["z"][0] - S[:, 2], S[:, 2] - SERVO["z"][1]])
    worst = min(worst, float(d.min()))
num["pusher_centre_line_to_servo_case_min_mm (over the whole range; the bar is 6 mm wide)"] = round(worst, 1)
gap = {}
for ln in ("r_out_link", "r_in_link", "l_out_link", "l_in_link", "l_link"):   # the pusher against the other moving links
    g = 1e9
    for q in np.arange(-0.66, 0.751, 0.03):
        V = np.unique(placed(ln, q).reshape(-1, 3).round(1), axis=0)
        S = sample(pusher_at(q), 25)
        g = min(g, float(np.sqrt(((V[:, None, :] - S[None, :, :]) ** 2).sum(-1)).min()))
    gap[ln] = round(g, 1)
num["pusher_centre_line_to_other_links_min_mm (mesh vertices; the bar is 6 mm wide)"] = gap
num["assumed"] = {"laser": [LASER_D, LASER_L], "button_from_tail": BUTTON, "press": PRESS, "servo_case": SERVO}
(HERE / "v1_numbers.json").write_text(json.dumps(num, indent=1))
print(json.dumps(num, indent=1))

# ---- the drawing
GREY, DARK, ORANGE, BLUE, GREEN = "#c9ccd1", "#4a4f57", "#e8792b", "#2f6fb5", "#1d9a4a"
VIEWS = {"top": (1, 2, "y", "z"), "side": (0, 2, "x", "z"), "front": (1, 0, "y", "x")}   # (horizontal, vertical)


def silhouette(ax, tris, view, color=GREY, alpha=1.0, z=1):
    h, v = VIEWS[view][:2]
    ax.add_collection(PolyCollection(tris[:, :, [h, v]], facecolors=color, edgecolors=color, linewidths=0.2, alpha=alpha, zorder=z))


def rect(ax, view, bx, by, bz, **kw):
    b = (bx, by, bz)
    h, v = VIEWS[view][:2]
    ax.add_patch(Rectangle((b[h][0], b[v][0]), b[h][1] - b[h][0], b[v][1] - b[v][0], **kw))


def dim(ax, p0, p1, text, off=(0, 0), color=DARK, ha="center", va="center"):
    ax.annotate("", xy=p0, xytext=p1, arrowprops=dict(arrowstyle="<->", color=color, lw=0.8, shrinkA=0, shrinkB=0), zorder=9)
    m = (np.array(p0) + np.array(p1)) / 2 + off
    ax.text(m[0], m[1], text, fontsize=7.5, color=color, ha=ha, va=va, zorder=10,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def note(ax, xy, xytext, text, color=DARK):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=7.5, color=color, zorder=10,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.6), bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def gripper(ax, view, q, alpha=1.0):
    silhouette(ax, PALM, view, GREY, alpha)
    for ln in CHAIN:
        silhouette(ax, placed(ln, q), view, "#aeb3ba" if "out" in ln else "#bcc0c6", alpha, z=2)


def parts(ax, view, q, ghost=False):
    h, v = VIEWS[view][:2]
    a = 0.35 if ghost else 0.9
    r_in, r_out = BORE / 2, BORE / 2 + TUBE_WALL
    if not ghost:
        if view == "front":
            ax.add_patch(Circle((0, AXIS_X), r_out, fc=ORANGE, ec="k", lw=0.6, alpha=0.85, zorder=4))
            ax.add_patch(Circle((0, AXIS_X), LASER_D / 2, fc="#f4e04d", ec="k", lw=0.6, zorder=5))
            rect(ax, view, (SERVO["x"][1], SERVO["x"][1] + 3), (-29.5, 29.5), (22, 50), fc=ORANGE, ec="k", lw=0.6, alpha=0.85, zorder=4)   # saddle
            for s in (-1, 1):
                rect(ax, view, (18.0, SERVO["x"][1] + 3), sorted((s * 26.5, s * 29.5)), (22, 50), fc=ORANGE, ec="k", lw=0.6, alpha=0.85, zorder=4)
            rect(ax, view, (AXIS_X + r_out - 1, SERVO["x"][1]), (-10, 10), (50, 55), fc=ORANGE, ec="k", lw=0.6, alpha=0.6, zorder=3)        # web
        else:
            lo = AXIS_X if view == "side" else 0.0
            b = {"x": (AXIS_X - r_out, AXIS_X + r_out), "y": (-r_out, r_out), "z": TUBE_Z}
            rect(ax, view, b["x"], b["y"], b["z"], fc=ORANGE, ec="k", lw=0.6, alpha=0.55, zorder=4)
            b = {"x": (AXIS_X - LASER_D / 2, AXIS_X + LASER_D / 2), "y": (-LASER_D / 2, LASER_D / 2), "z": (TAIL_Z, TAIL_Z + LASER_L)}
            rect(ax, view, b["x"], b["y"], b["z"], fc="#f4e04d", ec="k", lw=0.6, alpha=0.9, zorder=5)
            if view == "top":                                      # the assumed button, on the -y side
                rect(ax, view, (0, 0), (-LASER_D / 2 - 0.8, -LASER_D / 2 + 0.6), (TAIL_Z + BUTTON[0], TAIL_Z + BUTTON[1]), fc="red", ec="k", lw=0.5, zorder=6)
                rect(ax, view, (0, 0), (-29.5, 29.5), (22, 50), fc=ORANGE, ec="k", lw=0.6, alpha=0.25, zorder=3)   # saddle over the servo
                rect(ax, view, (0, 0), (-10, 10), (50, 55), fc=ORANGE, ec="k", lw=0.6, alpha=0.55, zorder=3)
            else:
                rect(ax, view, (SERVO["x"][1], SERVO["x"][1] + 3), (0, 0), (22, 50), fc=ORANGE, ec="k", lw=0.6, alpha=0.85, zorder=4)
                rect(ax, view, (AXIS_X + r_out - 1, SERVO["x"][1] + 3), (0, 0), (50, 55), fc=ORANGE, ec="k", lw=0.6, alpha=0.85, zorder=4)
            ax.plot(*[[0, 0], [TAIL_Z - 6, TAIL_Z + LASER_L + 62]][::1] if view == "top" else ([AXIS_X, AXIS_X], [TAIL_Z - 6, TAIL_Z + LASER_L + 62]),
                    color=GREEN, lw=0.8, ls="-.", zorder=6)
    P = pusher_at(q)
    ax.plot(P[:, h], P[:, v], color=BLUE, lw=5.0, alpha=a, solid_capstyle="round", solid_joinstyle="round", zorder=7)
    ax.plot(P[-1, h], P[-1, v], "o", color="k", ms=3, alpha=a, zorder=8)


fig = plt.figure(figsize=(16.5, 11.7))
gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 0.95], height_ratios=[1.45, 1.0], hspace=0.14, wspace=0.12)
fig.suptitle("ROSpider laser holder v1 (concept): pointer fixed to the gripper body, switched by the gripper servo's crank\n"
             "gripper_link frame, mm.  Gripper = vendor meshes, pointer = nominal 13 x 90 (irc2026), button place assumed.  Not printed, not fitted.",
             fontsize=11, y=0.975)

# top view (looking from the servo side, -x direction): the switching
ax = fig.add_subplot(gs[0, 0])
gripper(ax, "top", Q_ON)
parts(ax, "top", Q_OFF, ghost=True)
parts(ax, "top", Q_ON)
t_on, t_off = with_crank(tip, Q_ON), with_crank(tip, Q_OFF)
ax.plot(PIVOT[1], PIVOT[2], "+", color="k", ms=10, zorder=9)
note(ax, (PIVOT[1], PIVOT[2]), (-60, 24), "crank axis (r_joint),\ndriven by the gripper servo")
note(ax, (t_on[1], t_on[2]), (-62, 78), f"pusher at ON  r_joint {Q_ON:+.2f} rad\nM3 adjusting screw, {PRESS} mm into the button", BLUE)
note(ax, (t_off[1], t_off[2]), (-62, 92), f"pusher at OFF  {Q_OFF:+.2f} rad\n{num['screw_gap_to_pointer_at_off_mm']:.1f} mm off the pointer", BLUE)
note(ax, (-LASER_D / 2, TAIL_Z + 10), (-62, 50), "side button (assumed 5-15 mm\nfrom the tail, facing -y)", "red")
note(ax, (r := 20, 36)[0:2], (36, 8), "saddle on the servo case", ORANGE)
note(ax, (6, 85), (30, 118), "tube, bore 14", ORANGE)
note(ax, (0, TAIL_Z + LASER_L), (22, 150), f"laser exit z = {TAIL_Z + LASER_L:.0f}")
note(ax, (0, TAIL_Z + LASER_L + 50), (22, 190), "laser spot: 50 mm ahead (tool point)", GREEN)
dim(ax, (-LASER_D / 2, 132), (LASER_D / 2, 132), "13")
dim(ax, (42, TAIL_Z), (42, TAIL_Z + LASER_L), "90", off=(4, 0))
dim(ax, (52, TUBE_Z[0]), (52, TUBE_Z[1]), "44", off=(4, 0))
dim(ax, (-pads["on"] / 2, 112), (pads["on"] / 2, 112), f"pads {pads['on']:.1f} apart at ON", off=(0, 4))
ax.set_title("TOP (seen from the servo side): closing the gripper swings the screw onto the button", fontsize=9)
ax.set_xlim(-66, 62); ax.set_ylim(-8, 200)

# side view
ax = fig.add_subplot(gs[0, 1])
gripper(ax, "side", Q_ON)
silhouette(ax, mesh_of("link5") * 1000.0 - [0, 0, 3.5], "side", "#dfe1e4")
parts(ax, "side", Q_ON)
dim(ax, (0, 148), (AXIS_X, 148), "14", off=(0, 4))
ax.plot([0, 0], [-8, 200], color=DARK, lw=0.6, ls="-.")
note(ax, (0, 180), (-27, 188), "tool axis (joint5)")
note(ax, (AXIS_X, 170), (22, 178), "laser axis", GREEN)
note(ax, (20, 35), (30, 70), "gripper servo\n(last motor)")
note(ax, (SERVO["x"][1] + 1.5, 40), (30, 20), "saddle", ORANGE)
note(ax, (22, 52), (30, 58), "web to the tube", ORANGE)
P = pusher_at(Q_ON)
note(ax, (P[1, 0] - 6, P[1, 2]), (-30, 96), "post from the crank\nup past the finger bars", BLUE)
note(ax, (-5, 60), (-30, 40), "crank and fingers\n(x < 3.3)")
dim(ax, (-12, 50), (-12, TAIL_Z), "4", off=(-4, 0))
dim(ax, (-20, 0), (-20, TAIL_Z + LASER_L), f"{TAIL_Z + LASER_L:.0f}", off=(-5, 0))
ax.set_title("SIDE: the pointer sits above the fingers, ahead of the servo", fontsize=9)
ax.set_xlim(-34, 60); ax.set_ylim(-8, 200)

# front view
ax = fig.add_subplot(gs[0, 2])
gripper(ax, "front", Q_ON)
parts(ax, "front", Q_ON)
dim(ax, (34, 0), (34, AXIS_X), "14", off=(5, 0))
dim(ax, (-BORE / 2 - TUBE_WALL, AXIS_X + 13), (BORE / 2 + TUBE_WALL, AXIS_X + 13), "tube 18.8", off=(0, 3))
dim(ax, (-29.5, 36), (29.5, 36), "saddle 59 (servo case 53)", off=(0, 3))
note(ax, (-9, AXIS_X), (-58, 6), "screw through the\ntube's window", BLUE)
ax.axhline(3.3, color=DARK, lw=0.5, ls=":")
ax.text(-60, 3.9, "finger bars below x = 3.3", fontsize=7, color=DARK, ha="left")
ax.set_title("FRONT (looking back along the tool)", fontsize=9)
ax.set_xlim(-62, 44); ax.set_ylim(-16, 46)

# motion: the pusher over the gripper's range
ax = fig.add_subplot(gs[1, 0])
for q, a in ((Q_OPEN, 0.25), (0.0, 0.25), (Q_OFF, 0.5), (Q_ON, 1.0)):
    for ln in ("r_link", "r_in_link", "r_out_link"):
        silhouette(ax, placed(ln, q), "top", "#bcc0c6", a * 0.8, z=2)
    P = pusher_at(q)
    ax.plot(P[:, 1], P[:, 2], color=BLUE, lw=4, alpha=a, solid_capstyle="round", zorder=7)
    ax.text(P[1, 1] - 3, P[1, 2] + (3 if q != Q_OFF else -4), f"{q:+.2f}", fontsize=7.5, color=BLUE, ha="right")
silhouette(ax, PALM, "top", GREY, 0.5)
rect(ax, "top", (0, 0), (-LASER_D / 2, LASER_D / 2), (TAIL_Z, 110), fc="#f4e04d", ec="k", lw=0.6, zorder=5)
ax.plot(PIVOT[1], PIVOT[2], "+", color="k", ms=10, zorder=9)
ax.set_title("TOP, right finger only: the pusher at r_joint = -0.60 (ON), -0.50 (OFF), 0.00, +0.40 rad", fontsize=9)
ax.set_xlim(-78, 16); ax.set_ylim(10, 112)

# the table
ax = fig.add_subplot(gs[1, 1:])
ax.axis("off")
rows = [
    ("Parts", "A bracket (orange): saddle on the servo case + neck 20 x 5 + tube.  B pusher (blue): clip on the crank + post 6 x 10 + M3 screw."),
    ("ON / OFF", f"r_joint {Q_ON:+.2f} / {Q_OFF:+.2f} rad.  Pads {pads['on']:.1f} / {pads['off']:.1f} mm apart: the gripper still grips anything thicker without switching."),
    ("Screw travel", f"{num['screw_travel_per_0.01rad_mm']:.2f} mm per 0.01 rad; {num['screw_gap_to_pointer_at_off_mm']:.1f} mm clear at OFF; "
                     f"{num['screw_past_surface_at_limit_closed_mm']:.1f} mm past the surface at the closed limit (-0.66)."),
    ("Adjustment", "The M3 screw sets how deep the button is pressed, so the unknown button travel is tuned on the robot, not in the print."),
    ("Latching button?", "If the button toggles (click on, click off): close to ON and open again = one click. Works for both kinds of button."),
    ("Laser", f"axis x = +{AXIS_X:.0f}, y = 0, parallel to the tool; exit z = {TAIL_Z + LASER_L:.0f} ({TAIL_Z + LASER_L + 3.5:.1f} in link5). "
              "Does not move when the gripper opens (v0: it rode on a finger)."),
    ("Clearance", f"pusher centre line, whole range: {worst:.1f} mm to the servo case, {min(gap.values()):.1f} mm to the other finger links "
                  "(bar 6 mm wide, so 3 mm less).  Tube rear 2 mm ahead of the servo.\nSaddle legs end at x = 18, above the pusher arm (x 11-17)."),
    ("Not known yet", "1) where the real button is and whether it latches  2) how the saddle is fixed: the real servo case's screws / free faces\n"
                      "3) the crank's real shape where the clip goes  4) camera view with this layout (v0's was checked, this one not)"),
]
y = 0.97
for k, vtext in rows:
    ax.text(0.0, y, k, fontsize=9, weight="bold", va="top", transform=ax.transAxes)
    ax.text(0.17, y, vtext, fontsize=9, va="top", transform=ax.transAxes)
    y -= 0.105 + 0.05 * vtext.count("\n")

for a in fig.axes[:4]:
    a.set_aspect("equal")
    a.tick_params(labelsize=7)
    a.grid(True, lw=0.3, color="#e4e6e9")
    a.set_axisbelow(True)
fig.axes[0].set_xlabel("y [mm]", fontsize=8); fig.axes[0].set_ylabel("z [mm]", fontsize=8)
fig.axes[1].set_xlabel("x [mm]", fontsize=8); fig.axes[2].set_xlabel("y [mm]", fontsize=8); fig.axes[2].set_ylabel("x [mm]", fontsize=8)
fig.axes[3].set_xlabel("y [mm]", fontsize=8); fig.axes[3].set_ylabel("z [mm]", fontsize=8)
fig.savefig(HERE / "v1_drawing.png", dpi=130, bbox_inches="tight", facecolor="white")
print("wrote", HERE / "v1_drawing.png")
