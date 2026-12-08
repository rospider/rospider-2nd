"""Material round the 3 wrist M2 screws of a laser body STL: ray-march outward from each hole at several heights.

Usage (Isaac container): $ISAAC_PY hardware/laser_tool/common/wrist_walls.py 18   -> reads v18/v18_body.stl
Prints, per screw and height, the thinnest wall (mm) measured from the hole / counterbore edge outward.
"""
import struct, sys, math, json
from pathlib import Path
import numpy as np
from manifold3d import Manifold, Mesh
v = sys.argv[1]
p = Path(__file__).resolve().parent.parent / f"v{v}" / f"v{v}_body.stl"
b = open(p, "rb").read(); n = struct.unpack("<I", b[80:84])[0]
a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
V = a["v"].reshape(-1, 3)
uniq, inv = np.unique(np.round(V, 5), axis=0, return_inverse=True)
body = Manifold(Mesh(vert_properties=uniq.astype(np.float32), tri_verts=inv.reshape(-1, 3).astype(np.uint32)))
print("status", body.status(), "vol", round(body.volume(), 1))
out = {}
for (x, y) in ((-7.0, 0.0), (0.0, 7.0), (0.0, -7.0)):
    row = {}
    R1, R2 = (1.4, 2.4) if int(v) >= 18 else (1.2, 2.2)
    for z, r0 in ((1.25, R1), (3.2, R2), (4.5, R2), (6.0, R2)):
        cs = body.slice(z)
        polys = cs.to_polygons()
        edges = []
        for poly in polys:
            P = np.asarray(poly); Q = np.roll(P, -1, axis=0); edges.append(np.hstack([P, Q]))
        E = np.vstack(edges)
        def inside_pt(px, py):
            x1, y1, x2, y2 = E.T
            c = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1)
            return bool(c.sum() % 2)
        walls = []
        for ang in range(0, 360, 5):
            dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            # march from the hole edge outward: thickness of the first material run
            t = 0.0; inside = False; start = None; th = 0.0
            for k in range(1, 400):
                d = r0 + 0.02 * k
                pt = (x + d * dx, y + d * dy)
                m = inside_pt(*pt)
                if m and not inside: inside, start = True, d
                if inside and not m: th = d - start; break
                if not inside and d > r0 + 0.3: th = 0.0; break   # no material next to the hole in this direction
            else:
                th = 8.0 if inside else 0.0
            walls.append(round(th, 2))
        row[f"z{z}"] = {"min_wall_mm": min(walls), "angle_of_min": int(5 * int(np.argmin(walls))), "walls_every_45deg": walls[::9]}
    out[f"screw ({x:+.0f},{y:+.0f})"] = row
print(json.dumps(out, indent=1))
