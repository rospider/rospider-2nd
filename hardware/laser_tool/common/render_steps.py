#!/usr/bin/env python3
"""Assembly steps of laser end effector v7 / v8, one shaded picture per step -> v7_steps.png / v8_steps.png.

  render_steps.py v8      (default v8; v7 draws the flange-and-inserts bracket of v7)

The part that goes on in a step is coloured, what is already on is grey; black arrows show the
direction the part goes on and where each screw goes in. Geometry from make_laser_v7.py (exec'd up
to its checks). Run in the Isaac container like make_laser_v7.py.
"""
import math
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VER = sys.argv[1] if len(sys.argv) > 1 else "v8"
p = HERE.parent / VER / f"make_laser_{VER}.py"
G = {"__file__": str(p), "__name__": "v7"}
MARK = "# 1. moving parts over the range" if VER in ("v9", "v10", "v11", "v12", "v13", "v14") else "# ======================================================================= checks"
sys.argv = sys.argv[:1]
exec(compile(p.read_text().split(MARK)[0], str(p), "exec"), G)
at, cyl, tf, jaw_T = G["at"], G["cyl"], G["tf"], G["jaw_T"]
Q_OFF, SHAFT = G["Q_OFF"], G["SHAFT"]
body, cover, servo, jaw, arm_B, bush, bracket, pointer, press = (G[k] for k in ("body", "cover", "servo", "jaw", "arm_B", "bush", "bracket", "pointer_p", "press"))
crank = at(G["crank_l"] if "crank_l" in G else G["crank"], Q_OFF) if ("crank_l" in G or "crank" in G) else None
jaw0, B0, press0 = at(jaw, Q_OFF), at(arm_B, Q_OFF), at(press, Q_OFF)
disc = cyl("z", (0, 0), G["HORN5_R"], (-5.6, 0.0), 48)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

GREY, DARK = "#c9ccd1", "#3a3f47"
C = {"body": "#e8792b", "servo": "#5b6470", "cover": "#f2b277", "crank": "#2f6fb5", "jaw": "#1d9a4a", "armB": "#27b35c",
     "bush": "#0b5d2a", "press": "#c0392b", "bracket": "#7b52c7", "pointer": "#f4e04d"}


def P(v):
    """gripper (x down, y, z forward) -> plot (z forward, y, up)."""
    v = np.asarray(v, float)
    return np.stack([v[..., 2], v[..., 1], -v[..., 0]], -1)


def draw(ax, items, elev, azim):
    tris, cols = [], []
    e, a = math.radians(elev), math.radians(azim)
    view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    L = view + np.array([0.0, 0.0, 0.7]); L /= np.linalg.norm(L)
    for m, col in items:
        mesh = m.to_mesh()
        t = P(np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)])
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        k = 0.38 + 0.62 * np.abs(n @ L)
        tris.append(t); cols.append(np.clip(np.asarray(to_rgb(col))[None, :] * k[:, None], 0, 1))
    pc = Poly3DCollection(np.concatenate(tris), facecolors=np.concatenate(cols), edgecolors="none")
    ax.add_collection3d(pc)
    ax.set_xlim(-10, 110); ax.set_ylim(-50, 50); ax.set_zlim(-60, 35); ax.set_box_aspect((120, 100, 90))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([0, 50, 100]); ax.set_yticks([-40, 0, 40]); ax.set_zticks([-40, 0, 30])
    ax.tick_params(labelsize=6); ax.set_xlabel("forward", fontsize=7); ax.set_ylabel("y", fontsize=7); ax.set_zlabel("up", fontsize=7)


def arrow(ax, start, vec, text=None, col="k"):
    s, v = P(start), P(vec)
    ax.quiver(*s, *v, color=col, linewidth=1.8, arrow_length_ratio=0.22)
    if text:
        ax.text(*(s - 0.08 * v), text, fontsize=7, color=col)


def grey(*ms):
    return [(m, GREY) for m in ms]


WR = G["WRIST_SCREWS"]; CS = G["COVER_SCREWS"]; BS = G.get("BR_SCREWS"); BSc = G["B_SCREWS"]
steps = []
steps.append(("1  body onto the wrist disc: centring lip round the disc, 3 x M2 x 6 from the front" + (" (through the channel)" if VER != "v7" else ""),
              [(disc, DARK), (body, C["body"])], (28, -40),
              [((x, y, 40), (0, 0, -32), "M2" if i == 0 else None) for i, (x, y) in enumerate(WR)]))
steps.append(("2  servo into the body from the open +y side (horn out)",
              [(disc, DARK)] + grey(body) + [(servo, C["servo"])], (22, 55),
              [(((G["S_X"][0] + G["S_X"][1]) / 2, 60, 22), (0, -38, 0), "servo")]))
steps.append(("3  cover over the horn, 4 x M3 x 10 self-tapping from +y",
              [(disc, DARK)] + grey(body, servo) + [(cover, C["cover"])], (22, 55),
              [((x, 45, z), (0, -30, 0), "M3" if i == 0 else None) for i, (x, z) in enumerate(CS)]))
steps.append(("4  vendor crank on the spline, bar forward at OFF + its horn screw",
              [(disc, DARK)] + grey(body, servo, cover) + [(crank, C["crank"])], (22, 55),
              [((SHAFT[0], 55, SHAFT[2]), (0, -33, 0), "horn screw")]))
steps.append(("5  jaw (arm A + bar): in from the front 3.8 mm off to +y, then -y: the crank drops into arm A's pocket",
              [(disc, DARK)] + grey(body, servo, cover, crank) + [(jaw0, C["jaw"])], (22, 55),
              [((20, 25, 110), (0, 0, -40), "slide back"), ((20, 40, 60), (0, -12, 0), "-y 3.8")]))
B_pts = [tf(np.array([[x, 0.0, z]]), jaw_T(Q_OFF))[0] for x, z in BSc]
steps.append(("6  arm B with its bush from -y onto the insert; M3 x 12 + washer (pivot), 2 x M3 x 10 into the bar",
              [(disc, DARK)] + grey(body, servo, cover, crank, jaw0) + [(B0, C["armB"]), (bush, C["bush"])], (22, -55),
              [((SHAFT[0], -60, SHAFT[2]), (0, 30, 0), "pivot"), ((B_pts[0][0], -55, B_pts[0][2]), (0, 27, 0), "2 x M3"),
               ((B_pts[1][0], -55, B_pts[1][2]), (0, 27, 0), None)]))
steps.append(("7  press screw (M3 x 12 button head, dome up) down through the slot; upper nut = height, lower nut = lock",
              [(disc, DARK)] + grey(body, servo, cover, crank, jaw0, B0, bush) + [(press0, C["press"])], (28, -50),
              [((G["TIP"][0] - 30, 0, G["Z_BTN"]), (24, 0, 0), "press screw")]))
loaded = [(bracket, C["bracket"]), (pointer, C["pointer"])]
if VER == "v7":
    steps.append(("8  pointer into the bracket on the bench (from behind, front on the lip, button down, 2 ear screws);\n"
                  "    bracket on along -z, 2 x M3 x 10 into the inserts. Charging = undo these 2 screws",
                  [(disc, DARK)] + grey(body, servo, cover, crank, jaw0, B0, bush, press0) + loaded, (24, -50),
                  [((-30, 0, 135), (0, 0, -25), "bracket"), ((BS[0][0], BS[0][1], 45), (0, 0, -30), "2 x M3"),
                   ((BS[1][0], BS[1][1], 45), (0, 0, -30), None)]))
else:
    BO = G["BOLTS"]
    steps.append(("8  pointer into the bracket on the bench (front on the lip, button down, 2 ear screws); spine slides back into "
                  "the channel to the back plate; 2 x M3 x 18 from +y into nuts in the -y cheek. Charging = undo the 2 bolts, slide forward",
                  [(disc, DARK)] + grey(body, servo, cover, crank, jaw0, B0, bush, press0) + loaded, (24, 50),
                  [((-30, 0, 135), (0, 0, -25), "bracket"), ((BO[0][0], 40, BO[0][1]), (0, -28, 0), "2 x M3 x 18"),
                   ((BO[1][0], 40, BO[1][1]), (0, -28, 0), None)]))


if VER in ("v10", "v11", "v12", "v13", "v14"):
    cable, robot = G["cable"], G["ROBOT0"]
    AH, AY1 = G["A_HOLES"], G["A_Y"][1]
    A_pts = [tf(np.array([[SHAFT[0] + dx, AY1, SHAFT[2] + dz]]), jaw_T(Q_OFF))[0] for dx, dz in AH]
    sub = [body, servo, cable, cover, jaw0, B0, bush, press0]
    steps = []
    steps.append(("1  bench: servo (real mesh) into the body from the open +y side; plug the cable into the rear connector through the -y wall window",
                  [(body, GREY), (servo, C["servo"]), (cable, "#222222")], (22, -55),
                  [(((G["S_X"][0] + G["S_X"][1]) / 2, -55, 18), (0, 30, 0), "plug"), ((25, 60, 18), (0, -35, 0), "servo")]))
    steps.append(("2  cover over the horn disc, 4 x M3 x 10 flat head from +y",
                  grey(body, servo, cable) + [(cover, C["cover"])], (22, 55),
                  [((x, 45, z), (0, -30, 0), "M3" if i == 0 else None) for i, (x, z) in enumerate(CS)]))
    steps.append(("3  horn disc back on the spline at the tooth nearest the jaw's OFF angle (servo at 500); its centre screw",
                  grey(body, cable, cover) + [(servo, C["servo"])], (22, 55),
                  [((SHAFT[0], 55, SHAFT[2]), (0, -33, 0), "horn screw")]))
    steps.append(("4  jaw (arm A + bar): in from the front 3.6 mm off to +y, then -y onto the disc; 4 x M2 x 6 into the disc",
                  grey(body, servo, cable, cover) + [(jaw0, C["jaw"])], (22, 55),
                  [((20, 25, 110), (0, 0, -40), "slide back")] + [((pt[0], pt[1] + 30, pt[2]), (0, -28, 0), "4 x M2" if i == 0 else None) for i, pt in enumerate(A_pts)]))
    steps.append(("5  arm B with its bush from -y; M2 x 12 + washer through bush and wall into the servo's brass insert (pivot = servo mount); "
                  "2 x M3 x 10 into the bar; cable tie round the cable at the lug",
                  grey(body, servo, cable, cover, jaw0) + [(B0, C["armB"]), (bush, C["bush"])], (22, -55),
                  [((SHAFT[0], -60, SHAFT[2]), (0, 30, 0), "pivot"), ((B_pts[0][0], -55, B_pts[0][2]), (0, 27, 0), "2 x M3"),
                   ((B_pts[1][0], -55, B_pts[1][2]), (0, 27, 0), None)]))
    if VER == "v14":
        steps.append(("6  nothing to fit: the flat press face (red) is part of the jaw, level with the pointer at ON and long enough "
                      "for any button place 43-50 mm; the press depth is set with the ON pulses",
                      grey(body, servo, cable, cover, jaw0, B0, bush) + [(press0, C["press"])], (28, -50),
                      [((G["TIP"][0] - 30, 0, G["Z_BTN"]), (24, 0, 0), "flat face")]))
    elif VER in ("v11", "v12", "v13"):
        steps.append(("6  nothing to fit: the press " + {"v12": "pad, gently domed,", "v13": "hemisphere", "v14": "face, flat and level at ON,"}.get(VER, "nub") + " (red) is printed on the jaw. Pick the jaw file nearest the measured button "
                      "(44 / 47 / 50 mm from the front); the press depth is set with the ON pulses",
                      grey(body, servo, cable, cover, jaw0, B0, bush) + [(press0, C["press"])], (28, -50),
                      [((G["TIP"][0] - 30, 0, G["Z_BTN"]), (24, 0, 0), "printed nub")]))
    else:
        steps.append(("6  press screw (M3 x 12 button head, dome up) down through the slot; upper nut = height, lower nut = lock",
                      grey(body, servo, cable, cover, jaw0, B0, bush) + [(press0, C["press"])], (28, -50),
                      [((G["TIP"][0] - 30, 0, G["Z_BTN"]), (24, 0, 0), "press screw")]))
    steps.append(("7  robot: the unit onto the wrist disc (lip round it), 3 x M2 x 6 from the front through the channel; cable to the joint5 servo",
                  [(robot, DARK)] + [(m, C["body"] if m is body else GREY) for m in sub], (24, -50),
                  [((x, y, 60), (0, 0, -50), "M2" if i == 0 else None) for i, (x, y) in enumerate(WR)]))
    BO = G["BOLTS"]
    steps.append(("8  pointer into the bracket on the bench, then the spine into the channel; 2 x M3 x 18 from +y into nuts in the -y cheek. "
                  "Charging = undo the 2 bolts, slide forward",
                  [(robot, DARK)] + grey(*sub) + loaded, (24, 50),
                  [((-30, 0, 135), (0, 0, -25), "bracket"), ((BO[0][0], 40, BO[0][1]), (0, -28, 0), "2 x M3 x 18"),
                   ((BO[1][0], 40, BO[1][1]), (0, -28, 0), None)]))
if VER == "v9":
    cable = G["cable"]
    robot = G["ROBOT0"]
    sub = [body, servo, cable, cover, crank, jaw0, B0, bush, press0]
    steps = []
    steps.append(("1  bench: servo (real mesh) into the body from the open +y side; plug the cable into the rear connector through the -y wall window",
                  [(body, GREY), (servo, C["servo"]), (cable, "#222222")], (22, -55),
                  [(((G["S_X"][0] + G["S_X"][1]) / 2, -55, 18), (0, 30, 0), "plug"), ((25, 60, 18), (0, -35, 0), "servo")]))
    steps.append(("2  cover over the horn, 4 x M3 x 10 flat head from +y (heads flush: arm A passes 1.7 mm over them)",
                  grey(body, servo, cable) + [(cover, C["cover"])], (22, 55),
                  [((x, 45, z), (0, -30, 0), "M3" if i == 0 else None) for i, (x, z) in enumerate(CS)]))
    steps.append(("3  crank (the one now on the gripper servo) on the spline, bar 15 deg below forward at OFF; horn screw",
                  grey(body, servo, cable, cover) + [(crank, C["crank"])], (22, 55),
                  [((SHAFT[0], 55, SHAFT[2]), (0, -33, 0), "horn screw")]))
    steps.append(("4  jaw (arm A + bar): in from the front 3.8 mm off to +y, then -y: the crank drops into arm A's pocket",
                  grey(body, servo, cable, cover, crank) + [(jaw0, C["jaw"])], (22, 55),
                  [((20, 25, 110), (0, 0, -40), "slide back"), ((20, 40, 60), (0, -12, 0), "-y 3.8")]))
    steps.append(("5  arm B with its bush from -y; M3 x 12 + washer (pivot), 2 x M3 x 10 into the bar",
                  grey(body, servo, cable, cover, crank, jaw0) + [(B0, C["armB"]), (bush, C["bush"])], (22, -55),
                  [((SHAFT[0], -60, SHAFT[2]), (0, 30, 0), "pivot"), ((B_pts[0][0], -55, B_pts[0][2]), (0, 27, 0), "2 x M3"),
                   ((B_pts[1][0], -55, B_pts[1][2]), (0, 27, 0), None)]))
    steps.append(("6  press screw (M3 x 12 button head, dome up) down through the slot; upper nut = height, lower nut = lock",
                  grey(body, servo, cable, cover, crank, jaw0, B0, bush) + [(press0, C["press"])], (28, -50),
                  [((G["TIP"][0] - 30, 0, G["Z_BTN"]), (24, 0, 0), "press screw")]))
    steps.append(("7  robot: the unit onto the wrist disc (lip round it), 3 x M2 x 6 from the front through the channel; cable to the joint5 servo",
                  [(robot, DARK)] + [(m, C["body"] if m is body else GREY) for m in sub], (24, -50),
                  [((x, y, 60), (0, 0, -50), "M2" if i == 0 else None) for i, (x, y) in enumerate(WR)]))
    BO = G["BOLTS"]
    steps.append(("8  pointer into the bracket on the bench, then the spine into the channel; 2 x M3 x 18 from +y into nuts in the -y cheek. "
                  "Charging = undo the 2 bolts, slide forward",
                  [(robot, DARK)] + grey(*sub) + loaded, (24, 50),
                  [((-30, 0, 135), (0, 0, -25), "bracket"), ((BO[0][0], 40, BO[0][1]), (0, -28, 0), "2 x M3 x 18"),
                   ((BO[1][0], 40, BO[1][1]), (0, -28, 0), None)]))
fig = plt.figure(figsize=(20, 12))
for i, (title, items, (el, az), arrows) in enumerate(steps):
    ax = fig.add_subplot(2, 4, i + 1, projection="3d")
    draw(ax, items, el, az)
    for s, v, t in arrows:
        arrow(ax, s, v, t)
    ax.set_title("\n".join(textwrap.wrap(title.replace("\n", " "), 58)), fontsize=8.5, loc="left")
fig.suptitle(f"Laser end effector {VER}: assembly steps (coloured = goes on in this step, grey = already on, arrows = direction / screws)", fontsize=12)
fig.tight_layout()
fig.savefig(HERE.parent / VER / f"{VER}_steps.png", dpi=95, facecolor="white")
print("wrote", HERE.parent / VER / f"{VER}_steps.png")
