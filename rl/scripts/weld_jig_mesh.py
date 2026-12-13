#!/usr/bin/env python3
"""The team's weld jig (design C, rospider/rospider-rl welding_jig, 12/09) as two meshes for the simulator.

  git clone --depth 1 --filter=blob:none --sparse https://github.com/rospider/rospider-rl.git data/external/rospider-rl-jig
  (cd data/external/rospider-rl-jig && git sparse-checkout set welding_jig)
  ./rospider shell "python3 /home/dev/rospider/rl/scripts/weld_jig_mesh.py"
  -> data/assets/weld_jig/jig_static.stl, jig_moving_H130.stl, jig.json

Design C: an L-shaped plate (shelf in front, wall behind) on two printed columns; a carriage slides on each
column and is clamped by an M6 knob at any seam height H = 130..300 mm. The jig's own code (welding_jig/src,
parts.py / parts_c.py / assemble_c.py) builds it from boxes in mm; this script only calls it:
  static  = the columns with their feet (C_lower_*, C_upper_*)
  moving  = everything that goes up and down with H (plates, splice, carriages, knobs, nuts, bolts, pins),
            written at H = 130: at height H it is the same mesh moved up by H - 130.
Jig frame (mm): x along the seam (0..400), y front (-) / back (+), z up from the floor; the seam (inside
corner of the L) is the line y = 0, z = H, x 0..400. jig.json has the numbers the data script needs.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "data/external/rospider-rl-jig/welding_jig/src"
sys.path.insert(0, str(SRC))

import assemble_c as AC  # noqa: E402
import parts as P  # noqa: E402
from mesher import mesh, write_stl  # noqa: E402

OUT = REPO / "data/assets/weld_jig"
OUT.mkdir(parents=True, exist_ok=True)
H0 = 130.0
parts = AC.design_C(H0)
static = [p for p in parts if p.name.startswith(("C_lower", "C_upper"))]
moving = [p for p in parts if p not in static]


def write(ps, path):
    tris = []
    for p in ps:
        T, _ = mesh(p)
        tris.append(T)
    import numpy as np
    T = np.concatenate(tris, 0)
    write_stl(str(path), T)
    return T


Ts = write(static, OUT / "jig_static.stl")
Tm = write(moving, OUT / "jig_moving_H130.stl")
info = {
    "units": "mm", "H0": H0, "H_range": [130.0, 300.0],
    "seam_x": [0.0, 2 * P.SEG], "seam_y": 0.0,
    "plate_t": P.T, "face": P.FACE,
    # the L plate at height H: shelf y -FACE..0, z H-T..H; wall y 0..T, z H..H+FACE (x 0..400)
    "plate_box_at_H0": [[0.0, 2 * P.SEG], [-P.FACE, P.T], [H0 - P.T, H0 + P.FACE]],
    "static_parts": [p.name for p in static], "moving_parts": [p.name for p in moving],
    "static_bbox": [Ts.reshape(-1, 3).min(0).tolist(), Ts.reshape(-1, 3).max(0).tolist()],
    "moving_bbox": [Tm.reshape(-1, 3).min(0).tolist(), Tm.reshape(-1, 3).max(0).tolist()],
    "triangles": {"static": int(len(Ts)), "moving": int(len(Tm))},
}
(OUT / "jig.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
