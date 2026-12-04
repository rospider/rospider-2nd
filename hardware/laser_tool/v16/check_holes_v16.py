#!/usr/bin/env python3
"""Are all the holes really in the v16 print files? Reads the STL files themselves (not the script's solids).

For every hole a probe slightly thinner than the hole is put along its axis over its depth: the probe must
not meet material (open = overlap 0). A ring just outside the hole must meet material (the hole sits in
the part). jaw and arm B files are at OFF, so their probes are moved to OFF too.

Run (Isaac container):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v16/check_holes_v16.py'
Writes v16_holes.json next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
p = HERE / "make_laser_v16.py"
G = {"__file__": str(p), "__name__": "holes"}
sys.argv = sys.argv[:1]
exec(compile(p.read_text().split("# ======================================================================= checks")[0], str(p), "exec"), G)
g = lambda k: G[k]
cyl, box, load_stl, at, tf, jaw_T = (G[k] for k in ("cyl", "box", "load_stl", "at", "tf", "jaw_T"))
Manifold = G["Manifold"]
Q_OFF = g("Q_OFF")
SH = g("SHAFT")

parts = {n: load_stl(HERE / f"v16_{n}.stl") for n in ("body", "cover", "jaw", "arm_b", "bush", "bracket")}
for n, m in parts.items():
    assert m.status().name == "NoError", n


def vol(a, b):
    return round(float((a ^ b).volume()), 3)


rows = []


def hole(part, name, axis, c, r, span, size, off=False, ring=True):
    """axis-aligned hole of radius r at centre c over span; probe r - 0.15, ring r + 0.3 .. r + 1.0"""
    pr = cyl(axis, c, r - 0.15, span, 48)
    rg = cyl(axis, c, r + 1.0, span, 48) - cyl(axis, c, r + 0.3, span, 48)
    if off:
        pr, rg = at(pr, Q_OFF), at(rg, Q_OFF)
    m = parts[part]
    o, mat = vol(pr, m), vol(rg, m)
    rows.append({"part": part, "hole": name, "size": size, "open (0 = open)": o, "material round it (> 0)": mat if ring else "-",
                 "ok": (o < 0.05) and (mat > 0.5 if ring else True)})


def window(part, name, bx, size, off=False):
    lo = [v[0] + 0.15 for v in bx]; hi = [v[1] - 0.15 for v in bx]
    pr = box((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]))
    if off:
        pr = at(pr, Q_OFF)
    o = vol(pr, parts[part])
    rows.append({"part": part, "hole": name, "size": size, "open (0 = open)": o, "material round it (> 0)": "-", "ok": o < 0.05})


# ---- body
BP_UP, Y_COV, Y_WALL, X_BOT = g("BP_UP"), g("Y_COV"), g("Y_WALL"), g("X_BOT")
for i, (x, y) in enumerate(g("WRIST_SCREWS")):
    hole("body", f"wrist M2 #{i + 1} ({x:+.0f},{y:+.0f})", "z", (x, y), 1.2, (-1.4, 2.4), "dia 2.4 through")
    hole("body", f"wrist M2 #{i + 1} counterbore", "z", (x, y), 2.2, (2.6, BP_UP - 0.1), "dia 4.4 from the front", ring=False)
hole("body", "link5 centre screw head", "z", (0, 0), 3.5, (-1.4, BP_UP - 0.1), "dia 7 through", ring=False)
CH = g("CH_IN_Y") + g("CH_T")
CHN = g("CH_IN_Y") + g("CH_T_N")
for i, (x, z) in enumerate(g("BOLTS")):
    hole("body", f"bracket bolt #{i + 1}, +y cheek", "y", (x, 0, z), 1.7, (g("CH_IN_Y") + 0.1, CH - 0.1), "dia 3.4")
    hole("body", f"bracket bolt #{i + 1}, -y cheek blind hole", "y", (x, 0, z), 1.7, (g("BOLT_END") + 0.1, -g("CH_IN_Y") - g("NUT_DEPTH") - 0.1), "dia 3.4, blind")
    hole("body", f"bracket bolt #{i + 1} nut pocket (inner face)", "y", (x, 0, z), 2.9, (-g("CH_IN_Y") - g("NUT_DEPTH") + 0.1, -g("CH_IN_Y") - 0.1), "M3 hex 5.8 AF x 2.7", ring=False)
    # the outer face is closed: a probe in the outer 1 mm over the bolt must meet material (overlap > 0)
    pr = cyl("y", (x, 0, z), 1.5, (-CHN + 0.1, g("BOLT_END") - 0.1), 48)
    o = vol(pr, parts["body"])
    rows.append({"part": "body", "hole": f"bracket bolt #{i + 1}: outer face closed", "size": "1 mm wall", "open (0 = open)": o,
                 "material round it (> 0)": "-", "ok": o > 0.5})
for i, (x, z) in enumerate(g("COVER_SCREWS")):
    hole("body", f"cover screw pilot #{i + 1}", "y", (x, 0, z), 1.25, (Y_COV[0] - g("CS_PILOT")["top" if x < 10 else "bottom"] + 0.2, Y_COV[0] - 0.1), "dia 2.5 (M3 self-tapping)")
hole("body", "pivot M2 through the -y wall (servo's brass insert)", "y", SH, 1.2, (Y_WALL[0] + 0.1, Y_WALL[1] - 0.1), "dia 2.4 through")
window("body", "plug window in the -y wall", [(a, b) for a, b in g("PLUG_WIN")], "6.2 x 8.9")
TIE, zc = g("TIE"), g("zc")
window("body", "cable-tie slot", [(TIE[0][0] - 1, TIE[0][1] + 1), (Y_WALL[0] - 2.9, Y_WALL[0] - 1.1), (zc + 3.5, zc + 6.5)], "3 x 1.8")
o = vol(g("servo"), parts["body"])
rows.append({"part": "body", "hole": "servo room (real servo mesh in it)", "size": "case + 0.3", "open (0 = open)": o, "material round it (> 0)": "-", "ok": o < 0.05})
# ---- cover
for i, (x, z) in enumerate(g("COVER_SCREWS")):
    hole("cover", f"screw #{i + 1}", "y", (x, 0, z), 1.7, (Y_COV[0] + 0.1, Y_COV[1] - 0.1), "dia 3.4")
    hole("cover", f"screw #{i + 1} countersink", "y", (x, 0, z), 2.6, (Y_COV[1] - 0.7, Y_COV[1] - 0.05), "90 deg, flat head flush", ring=False)
hole("cover", "horn", "y", SH, g("HORN_R") + 0.6, (Y_COV[0] + 0.1, Y_COV[1] - 0.1), "dia %.1f" % (2 * (g("HORN_R") + 0.6)))


def wall(part, name, c, r, w, span):
    """a FULL ring of material w thick round the hole (v16, user 12/04: v15's bottom cover pilot had 0.25 mm
    under it and passed `hole`, which only asks for some material near it)"""
    rg = cyl("y", c, r + w, span, 64) - cyl("y", c, r + 0.05, span, 64)
    share = vol(rg, parts[part]) / max(rg.volume(), 1e-9)
    rows.append({"part": part, "hole": name, "size": f"{w} mm wall all round", "open (0 = open)": "-",
                 "material round it (> 0)": round(share, 3), "ok": share > 0.97})


for i, (x, z) in enumerate(g("COVER_SCREWS")):
    dep = g("CS_PILOT")["top" if x < 10 else "bottom"]
    wall("body", f"cover screw pilot #{i + 1}: wall all round", (x, 0, z), 1.25, 1.5, (Y_COV[0] - dep + 0.2, Y_COV[0] - 0.1))
    wall("cover", f"cover screw #{i + 1}: wall all round", (x, 0, z), 1.7, 1.0, (Y_COV[0] + 0.1, Y_COV[1] - 1.8))
    wall("cover", f"cover screw #{i + 1} countersink: inside the tab", (x, 0, z), 3.2, 0.3, (Y_COV[1] - 0.3, Y_COV[1] - 0.05))
# ---- jaw (file at OFF)
A_Y = g("A_Y")
hole("jaw", "arm A centre (horn screw)", "y", SH, 3.4, (A_Y[0] + 0.1, A_Y[1] - 0.1), "dia 6.8", off=True)
hole("jaw", "arm A seat round the horn disc", "y", SH, g("HORN_R") + 0.25, (A_Y[0] + 0.1, g("HORN_TOP") - 0.1), "dia %.1f x 1.2" % (2 * (g("HORN_R") + 0.25)), off=True)
for i, (dx, dz) in enumerate(g("A_HOLES")):
    c = (SH[0] + dx, 0, SH[2] + dz)
    hole("jaw", f"arm A M2 #{i + 1}", "y", c, 1.2, (g("HORN_TOP") + 0.1, A_Y[1] - 0.1), "dia 2.4", off=True)
    hole("jaw", f"arm A M2 #{i + 1} counterbore", "y", c, 2.2, (A_Y[1] - 1.9, A_Y[1] - 0.05), "dia 4.4 x 2", off=True, ring=False)
B_Y = g("B_Y")
for i, (x, z) in enumerate(g("B_SCREWS")):
    hole("jaw", f"bar end pilot #{i + 1} (arm B)", "y", (x, 0, z), 1.25, (B_Y[1] + 0.1, B_Y[1] + 7.5), "dia 2.5 x 8", off=True)
# ---- arm B (file at OFF)
hole("arm_b", "pivot (rides on the bush)", "y", SH, 2.7, (B_Y[0] + 0.1, B_Y[1] - 0.1), "dia 5.4", off=True)
for i, (x, z) in enumerate(g("B_SCREWS")):
    hole("arm_b", f"screw to the bar #{i + 1}", "y", (x, 0, z), 1.7, (B_Y[0] + 0.1, B_Y[1] - 0.1), "dia 3.4", off=True)
# ---- bush
hole("bush", "M2 bore", "y", SH, 1.2, (B_Y[0] - 0.1, Y_WALL[0] - 0.1), "dia 2.4", ring=True)
# ---- bracket
for i, (x, z) in enumerate(g("BOLTS")):
    hole("bracket", f"spine bolt #{i + 1}", "y", (x, 0, z), 1.7, (-4.4, 4.4), "dia 3.4")
Zf, LIP = g("Z_FRONT"), g("LIP_IN")
hole("bracket", "irc ring bore (pointer)", "z", (0, 0), 7.2, (g("RING_Z")[0] + 0.1, Zf - 0.1), "dia 14.4")
hole("bracket", "irc front lip beam hole", "z", (0, 0), 2.6, (Zf + 0.05, Zf + 1.55), "beam exit", ring=False)
for zz in (4.0, 16.0):
    c = (15.47, 0, Zf - LIP + zz)                                       # measured off the irc STL (hole at irc x 36.62)
    hole("bracket", f"irc ear screw at irc z {zz:.0f}", "y", c, 1.7, (-3.4, 5.4), "dia 3.4 (irc)")
    hole("bracket", f"irc ear nut trap at irc z {zz:.0f}", "y", c, 2.9, (-6.5, -4.1), "M3 hex (irc), -y ear", ring=False)

out = {"all_ok": all(r["ok"] for r in rows), "n": len(rows), "holes": rows}
(HERE / "v16_holes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for r in rows:
    print(("OK  " if r["ok"] else "BAD ") + f'{r["part"]:8s} {r["hole"]:52s} {r["size"]:30s} open {r["open (0 = open)"]:<7} ring {r["material round it (> 0)"]}')
print("all ok:", out["all_ok"], "of", len(rows))
