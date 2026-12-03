#!/usr/bin/env python3
"""Draws occupied lines into a saved map: places a 2D lidar cannot see but the robot must not
enter, above all the top edge of a flight of stairs (docs/design/nav-plan.md 5.5). From the upper
floor the lidar looks over the stairs and the map shows free floor there.

  tools/map_keepout.py <map.yaml> --line x1,y1,x2,y2 [--line ...] [--room] [--out <name>]

Coordinates are in the map frame [m]; with --room they are room coordinates and <map>_origin.txt
(written by visit_places: the room pose of the map frame, x y yaw) converts them, which exists
only in the simulator. Writes <out>.pgm / .yaml (default <map>_keepout) and copies _origin.txt;
the map given is not changed. Lines are 2 cells wide.

Nav2's static layer then treats the line as a wall. AMCL (likelihood field) only rewards beam
ends that fall near an obstacle of the map, so a thin line no beam ends on costs it little.
"""
import argparse
import math
import re
import shutil
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("map")
ap.add_argument("--line", action="append", required=True)
ap.add_argument("--room", action="store_true")
ap.add_argument("--out", default="")
a = ap.parse_args()

src = Path(a.map)
text = src.read_text()
res = float(re.search(r"resolution:\s*([-\d.e]+)", text).group(1))
ox, oy, _ = (float(v) for v in re.search(r"origin:\s*\[([^\]]+)\]", text).group(1).split(","))
image = re.search(r"image:\s*(\S+)", text).group(1)
raw = (src.parent / image).read_bytes()
m = re.match(rb"P5\s+(?:#[^\n]*\n\s*)*(\d+)\s+(\d+)\s+(\d+)\s", raw)
w, h = int(m.group(1)), int(m.group(2))
img = np.frombuffer(raw[m.end():], dtype=np.uint8).reshape(h, w).copy()

start = None
if a.room:
    start = [float(v) for v in Path(str(src).replace(".yaml", "_origin.txt")).read_text().split()]


def to_map(x, y):
    if start is None:
        return x, y
    dx, dy, c, s = x - start[0], y - start[1], math.cos(-start[2]), math.sin(-start[2])
    return c * dx - s * dy, s * dx + c * dy


n = 0
for line in a.line:
    x1, y1, x2, y2 = (float(v) for v in line.split(","))
    (x1, y1), (x2, y2) = to_map(x1, y1), to_map(x2, y2)
    for t in np.linspace(0.0, 1.0, int(math.hypot(x2 - x1, y2 - y1) / (res / 2)) + 2):
        cx, cy = (x1 + t * (x2 - x1) - ox) / res, (y1 + t * (y2 - y1) - oy) / res
        for i in (int(cx), int(cx + 0.5)):
            for j in (int(cy), int(cy + 0.5)):
                if 0 <= i < w and 0 <= j < h:
                    img[h - 1 - j, i] = 0          # row 0 is the top of the picture
                    n += 1
out = Path(a.out) if a.out else src.with_name(src.stem + "_keepout")
out.with_suffix(".pgm").write_bytes(b"P5\n%d %d\n255\n" % (w, h) + img.tobytes())
out.with_suffix(".yaml").write_text(text.replace(image, out.with_suffix(".pgm").name))
origin = Path(str(src).replace(".yaml", "_origin.txt"))
if origin.exists():
    shutil.copy(origin, str(out) + "_origin.txt")
print(f"{out}.yaml: {len(a.line)} line(s), {n} cell writes, map {w} x {h} at {res} m")
