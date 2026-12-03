#!/usr/bin/env python3
"""Close-up of how v6 presses the pointer's button: side section at the pointer's centre plane and a
cross-section at the button, OFF and ON. Run in the Isaac container (as make_laser_v6.py)."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
src = (HERE / "make_laser_v6.py").read_text().split("# ---- files")[0]
V = {"__file__": str(HERE / "make_laser_v6.py"), "__name__": "v6"}
exec(compile(src, "make_laser_v6.py", "exec"), V)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from manifold3d import Manifold  # noqa: E402


def section(m, axis, at):
    """polygons of the solid cut by the plane axis = at, in the other two coordinates (world)."""
    if axis == "y":       # plane y = at -> (z, -x)
        cut = m.transform(np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, 1, 0, -at]], float)[:3, :4])
    else:                 # plane z = at -> (y, -x)
        cut = m.transform(np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, -at]], float)[:3, :4])
    return cut.slice(0.0).to_polygons()


pts_btn = Manifold.cylinder(1.0, 2.5, 2.5, 32).rotate([0, 90, 0]).translate([V["LASER_D"] / 2 - 0.3, 0, V["Z_BTN"]])
screw = lambda q: V["moved_q"](Manifold.cylinder(V["BOSS"][0][1] + 3.0 - V["TIP"][0], 1.5, 1.5, 24).rotate([0, 90, 0])  # noqa: E731
                               .translate([V["TIP"][0], 0, V["Z_BTN"]]), q)
fig, axs = plt.subplots(2, 2, figsize=(15, 11))
for row, (q, name) in enumerate(((V["Q_OFF"], "OFF (500 pulses): screw tip 3.6 mm below the button"),
                                 (V["Q_ON"], "ON (545 pulses): the crank turns, the screw pushes the button up 0.8 mm"))):
    parts = (("carrier", V["carrier"], "#e8792b"), ("pointer", V["pointer"], "#f4e04d"), ("button", pts_btn, "#d62728"),
             ("servo", V["servo"], "#5b6470"), ("crank", V["moved_q"](V["crank"], q), "#2f6fb5"),
             ("sleeve", V["sleeve_at"](q), "#1d9a4a"), ("screw", screw(q), "#222222"))
    for col, (axis, at, lim, xl) in enumerate((("y", -2.5, ((10, 80), (-40, 15)), "z forward [mm]"), ("z", V["Z_BTN"], ((-45, 20), (-40, 15)), "y [mm]"))):
        ax = axs[row, col]
        for pname, m, c in parts:
            for poly in section(m, axis, at if not (pname in ("screw", "button") and axis == "y") else 0.0):
                ax.add_collection(PolyCollection([np.asarray(poly)], facecolors=c, edgecolors="k", linewidths=0.3, alpha=0.85))
        ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel(xl); ax.set_ylabel("up [mm]")
        ax.set_title(("side section (crank plane, y = -2.5; screw and button drawn at y = 0)" if axis == "y" else "cross-section at the button (z = %.0f)" % at) + "\n" + name, fontsize=9)
        if row == 0:
            for txt, xy in ((("pointer", (25, 2)), ("button", (V["Z_BTN"] + 3, -9)), ("adjusting screw", (V["Z_BTN"] + 6, -16)),
                             ("sleeve", (V["Z_BTN"] + 6, -27)), ("crank (servo arm)", (14, -33)), ("ring", (65, 8))) if axis == "y" else
                            (("pointer", (-4, 0)), ("button", (3, -8)), ("screw", (3, -15)), ("sleeve", (-12, -24)), ("crank bar", (-14, -33)), ("servo", (-38, -25)))):
                ax.annotate(txt, xy=xy, fontsize=9, color="k", bbox=dict(fc="white", ec="none", alpha=0.8))
handles = [matplotlib.patches.Patch(color=c, label=n) for n, c in (("holder", "#e8792b"), ("pointer", "#f4e04d"), ("button", "#d62728"), ("servo", "#5b6470"),
                                                                  ("crank on the servo horn", "#2f6fb5"), ("sleeve on the crank", "#1d9a4a"), ("M3 adjusting screw", "#222222"))]
fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9)
fig.suptitle("v6: how the servo presses the laser button (button down; the servo turns the crank; the screw on the crank's sleeve pushes up)", fontsize=12)
fig.savefig(HERE / "v6_button.png", dpi=105, bbox_inches="tight", facecolor="white")
print("wrote v6_button.png")
