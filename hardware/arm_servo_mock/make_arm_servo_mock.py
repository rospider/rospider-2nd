#!/usr/bin/env python3
"""Rigid HX-35H mock-up for the ARM's joint2 (the servo right above the base turntable): one printed piece.

User (12/10): the arm's joint2 servo (above the rotating base) broke. Put a mock-up motor in its place, fixed, with
the rest of the arm on top of it; the bus cable goes straight from the joint1 servo to the next servo (daisy chain).
The user chose to freeze the joint at 0 rad (arm straight up, the CAD pose).

Same method as hardware/leg_servo_mock/make_servo_mock.py (the leg mock-up), with the arm's own parts. Sources (vendor
CAD, local/archive/hiwonder-rospider .../meshes/arm, internal, not in git; nothing measured on the real arm):
  - link1.STL holds the joint2 servo case as its own solid: HX-35H, 45.2 x 24.7 x 35.7, the same case as the legs'.
  - link2.STL holds the joint's two horn discs and the U bracket whose ears sit on them. These horns are NOT the leg's:
    dia 20.0 x 5.8 on link1's +y side, dia 19.0 x 5.5 on the -y side (the leg mock's are dia 19.5). Each has 4 screw
    holes on a 14 mm circle at 0 / 90 / 180 / 270 deg (dia 1.57 in the CAD).
  - URDF joint2: origin (-0.028, 0.452, 43.027) mm in link1, axis -y. At 0 rad link2's frame is link1's moved by that.
Frame of this script ("servo frame", mm): origin on the joint axis at the joint origin, z = link1 +y (the axis),
x = link1 x, y = -link1 z (so the case runs from y -10.1 to +35.1, toward the base).

The piece:
  - the case's outer envelope (every 0.25 mm slice along the axis with its outer loops filled; a slab only where both
    its ends are solid) united with the CAD case,
  - the two horn discs at their CAD diameters, from 1 mm inside the case to the faces the bracket's ears sit on,
  - 4 M2 pilot holes in each horn (dia 1.8, 8 mm deep), turned by -FREEZE_RAD about the axis (horns belong to link2),
  - M2 pilot holes (dia 1.8) in the case's z faces at the legs' case-hole places (same case): 6 mm deep at y 8.3,
    and the four corner holes right through top to bottom, y 32.75 and y -7.1 (12/10, as on the leg mock-up).
No connector: the cable from the joint1 servo goes straight to the joint3 servo.

Run (Isaac container, manifold3d in data/pydeps):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/arm_servo_mock/make_arm_servo_mock.py'
"""
import json
import math
import struct
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold, Mesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARC = ROOT / "local/archive/hiwonder-rospider/src/simulations/rospider_description/meshes/arm"
FREEZE_RAD = 0.0       # joint2 angle it holds (user, 12/10: straight up). With 4 holes any 90 deg step also fits
PILOT_D = 1.8          # M2 self-tapping into PLA (a small round hole prints small)
HORN_SCREW_DEPTH = 8.0
CASE_SCREW_DEPTH = 6.0
STEP = 0.25
SIMPLIFY_MM = 0.005
SEG = 96
J2 = np.array([-0.027885, 0.45188, 43.027])                        # URDF joint2 origin in link1 [mm]
RS = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)          # link1 -> servo frame: p_s = RS @ (p_l - J2)


def load(name):
    b = (ARC / f"{name}.STL").read_bytes(); n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(float) * 1000


def components(T):
    V = T.reshape(-1, 3); u, inv = np.unique(np.round(V, 4), axis=0, return_inverse=True); F = inv.reshape(-1, 3)
    par = np.arange(len(u))

    def f(i):
        r = i
        while par[r] != r:
            r = par[r]
        while par[i] != r:
            par[i], i = r, par[i]
        return r
    for a, b, c in F:
        ra = f(a); par[f(b)] = ra; par[f(c)] = ra
    roots = np.array([f(i) for i in range(len(u))])
    groups = {}
    for t in range(len(F)):
        groups.setdefault(roots[F[t, 0]], []).append(t)
    return [(u, F[ts]) for ts in groups.values()]


def mesh(V, F):
    return Mesh(vert_properties=np.array(V, dtype=np.float32, order="C", copy=True),
                tri_verts=np.array(F, dtype=np.uint32, order="C", copy=True))


def to_servo(u, link2=False):
    """link1 (or link2 at joint2 = 0) mm -> servo frame"""
    p = u + J2 if link2 else u
    return (p - J2) @ RS.T


def solid(V, F):
    """a CAD part as a solid; a part that is not a closed mesh becomes its convex hull (marked)"""
    m = Manifold(mesh(V, F))
    if m.status().name != "NoError" or m.volume() <= 0:
        return Manifold.hull_points(np.array(V[np.unique(F)], dtype=np.float32, order="C")), True
    return m, False


def size_of(u, F):
    P = u[F.ravel()]
    return np.sort(P.max(0) - P.min(0))


def cyl(c, r, z0, z1):
    return Manifold.cylinder(z1 - z0, r, r, SEG).translate([c[0], c[1], z0])


l1, l2 = components(load("link1")), components(load("link2"))
CASE_SIZE, HORN_A, HORN_B = (24.72, 35.7, 45.22), (20.0, 5.8, 20.0), (19.0, 5.5, 19.0)
BRACKET_SIZE = (27.95, 43.0, 29.63)
case = horn_a = horn_b = bracket = None
others_1, others_2 = [], []      # every other part of link1 / link2, for the overlap check
for u, F in l1:
    m, hull = solid(to_servo(u), F)
    if np.allclose(size_of(u, F), sorted(CASE_SIZE), atol=0.6):
        case = m
    else:
        others_1.append((m, hull, np.round(size_of(u, F), 1).tolist()))
for u, F in l2:
    m, hull = solid(to_servo(u, link2=True), F)
    s = size_of(u, F)
    if np.allclose(s, sorted(HORN_A), atol=0.3):
        horn_a = m
    elif np.allclose(s, sorted(HORN_B), atol=0.3):
        horn_b = m
    else:
        if np.allclose(s, sorted(BRACKET_SIZE), atol=0.6):
            bracket = m
        others_2.append((m, hull, np.round(s, 1).tolist()))
assert case is not None and horn_a is not None and horn_b is not None and bracket is not None
bbC, bbA, bbB = case.bounding_box(), horn_a.bounding_box(), horn_b.bounding_box()
RA, RB = 0.5 * (bbA[3] - bbA[0]), 0.5 * (bbB[3] - bbB[0])        # 10.0, 9.5
ZA_OUT, ZB_OUT = bbA[5], bbB[2]                                   # outer faces, where the ears sit (19.55, -20.45)


# ---- case envelope: every outer loop of every 0.25 mm slice, filled
def filled(zs):
    cs = CrossSection()
    for q in case.slice(float(zs)).to_polygons():
        q = np.asarray(q); x, y = q[:, 0], q[:, 1]
        if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0.05:
            cs = cs + CrossSection([q.tolist()])
    return cs


env = []
z = bbC[2]
while z < bbC[5] - 1e-6:
    zz = min(z + STEP, bbC[5])
    cs = filled(z + 0.01) ^ filled(zz - 0.01)
    if cs.area() > 0.05:
        env.append(Manifold.extrude(cs, zz - z).translate([0, 0, z]))
    z = zz
acc = env[0]
for e in env[1:]:
    acc = acc + e
envelope = acc + case


def face_z(xy, top):
    """the envelope's face height at (x, y): probe a thin column"""
    col = cyl(xy, 0.3, bbC[2] - 1, bbC[5] + 1) ^ envelope
    b = col.bounding_box()
    return b[5] if top else b[2]


# ---- horns and necks: the lowest case face under each disc, 1 mm into the case, out to the ear face
ring = [(r * math.cos(a), r * math.sin(a)) for r in (3.0, 6.0, 9.0) for a in np.radians(np.arange(0, 360, 30))]
z_case_hi = min(face_z(p, True) for p in ring)
z_case_lo = max(face_z(p, False) for p in ring)
piece = envelope + cyl((0, 0), RA, z_case_hi - 1.0, ZA_OUT) + cyl((0, 0), RB, ZB_OUT, z_case_lo + 1.0)

# ---- holes
holes = []
for k in range(4):
    a = math.radians(90 * k) - FREEZE_RAD
    c = (7.0 * math.cos(a), 7.0 * math.sin(a))
    holes.append(cyl(c, PILOT_D / 2, ZA_OUT - HORN_SCREW_DEPTH, ZA_OUT + 1))
    holes.append(cyl(c, PILOT_D / 2, ZB_OUT - 1, ZB_OUT + HORN_SCREW_DEPTH))
# the legs' case holes (x, y) = (8.3 / 32.75, +-10.25 / 10.1) along the case; here the case runs along y
CASE_HOLES = [(10.25, 8.3), (-10.25, 8.3), (10.1, 32.75), (-10.1, 32.75)]
# 12/10 (user): the case's four corner holes go right through, top face to bottom face, as on the leg mock-up. The
# vendor case has four long holes there (its own assembly screws); the far pair are also the bracket's mount holes.
# Leg (x, y) -> here (y, x): leg (32.75, +-10.1) and (-7.1, +-9.4).
CASE_THROUGH = [(10.1, 32.75), (-10.1, 32.75), (9.4, -7.1), (-9.4, -7.1)]
case_faces, cad_column = {}, {}
for xy in CASE_HOLES + [xy for xy in CASE_THROUGH if xy not in CASE_HOLES]:
    zt, zb = face_z(xy, True), face_z(xy, False)
    case_faces[str(xy)] = (round(zt, 2), round(zb, 2))
    if xy in CASE_THROUGH:
        # check the vendor case really has a long hole here: CAD material inside a dia 1.4 column, top to bottom
        cad_column[str(xy)] = round((cyl(xy, 0.7, zb - 1, zt + 1) ^ case).volume(), 2)
        holes.append(cyl(xy, PILOT_D / 2, zb - 1, zt + 1))
        continue
    holes.append(cyl(xy, PILOT_D / 2, zt - CASE_SCREW_DEPTH, zt + 1))
    holes.append(cyl(xy, PILOT_D / 2, zb - 1, zb + CASE_SCREW_DEPTH))
for h in holes:
    piece = piece - h
# the slabs leave many small triangles; rebuilt from bare vertices (so simplify() can merge across the boolean
# inputs) and simplified within 0.005 mm
_mm = piece.to_mesh()
piece = Manifold(mesh(np.asarray(_mm.vert_properties)[:, :3], _mm.tri_verts)).simplify(SIMPLIFY_MM)


def write_stl(m, path, header):
    mm = m.to_mesh(); V = np.asarray(mm.vert_properties)[:, :3]; F = np.asarray(mm.tri_verts)
    T = V[F]; N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(F), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = N, T
    path.write_bytes(header.encode()[:80].ljust(80, b" ") + struct.pack("<I", len(F)) + rec.tobytes())


write_stl(piece, HERE / "arm_j2_mock.stl", "ROSpider arm joint2 HX-35H mock-up (rigid), servo frame, mm")

# ---- checks against the vendor parts round it (joint2 = 0)
ov = {}
for tag, group in (("link1", others_1), ("link2 (horns excluded)", others_2)):
    for i, (m, hull, size) in enumerate(group):
        v = (piece ^ m).volume()
        if v > 0.01:
            ov[f"{tag} #{i} size {size}{' (convex hull: the part is not a closed mesh)' if hull else ''}"] = round(v, 2)
out = {
    "piece": {"volume_cm3": round(piece.volume() / 1000, 2), "mass_g_PLA_solid": round(piece.volume() / 1000 * 1.24, 1),
              "bbox_mm": [round(v, 2) for v in piece.bounding_box()], "triangles": piece.num_tri(),
              "status": str(piece.status())},
    "frame": "servo frame: origin on the joint2 axis at the URDF joint origin; z = link1 +y (axis); x = link1 x; "
             "y = -link1 z (the case runs toward the base, +y)",
    "horn_link1_+y": {"dia": round(2 * RA, 2), "outer_face_z": round(ZA_OUT, 2), "neck_from_z": round(z_case_hi - 1.0, 2)},
    "horn_link1_-y": {"dia": round(2 * RB, 2), "outer_face_z": round(ZB_OUT, 2), "neck_to_z": round(z_case_lo + 1.0, 2)},
    "horn_holes": f"4 x dia {PILOT_D} pilot per horn, {HORN_SCREW_DEPTH} deep, 14 mm circle, 0/90/180/270 deg, "
                  f"turned by {-FREEZE_RAD:.3f} rad",
    "case_holes (x, y): (top face z, bottom face z)": case_faces,
    "case_holes_through": [str(xy) for xy in CASE_THROUGH],
    "cad_case_material_in_through_columns_mm3 (dia 1.4; ~0 = the vendor case has a hole there)": cad_column,
    "freeze_rad": FREEZE_RAD,
    "bracket_ears_vs_piece_mm3 (should be 0)": round((piece ^ bracket).volume(), 2),
    "overlap_with_vendor_parts_mm3 (contact faces give small numbers)": ov or "none",
    "envelope_vs_cad_case_mm3 (case - envelope, should be ~0)": round((case - envelope).volume(), 2),
}
(HERE / "arm_j2_mock.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- picture: the piece, and the piece with the link2 bracket and the link1 parts round it
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def tris(m):
    mm = m.to_mesh()
    return np.asarray(mm.vert_properties)[:, :3][np.asarray(mm.tri_verts)]


def shade(T, L, rgb):
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    s = 0.35 + 0.6 * np.clip(N @ L, 0, 1)
    return np.c_[s * rgb[0], s * rgb[1], s * rgb[2]]


fig = plt.figure(figsize=(15, 5))
views = ((25, -60, False), (25, 120, False), (20, -50, True))
for i, (el, az, ctx) in enumerate(views):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    e, a_ = math.radians(el), math.radians(az)
    L = np.array([math.cos(e) * math.cos(a_), math.cos(e) * math.sin(a_), math.sin(e)])
    T = tris(piece)
    ax.add_collection3d(Poly3DCollection(T, facecolors=shade(T, L, (1.0, 1.0, 0.9)), edgecolors="none"))
    if ctx:
        Tb = tris(bracket)
        ax.add_collection3d(Poly3DCollection(Tb, facecolors=shade(Tb, L, (0.5, 0.65, 1.0)), edgecolors="none", alpha=0.6))
    ax.set_xlim(-25, 25); ax.set_ylim(-20, 40); ax.set_zlim(-25, 25); ax.view_init(el, az)
    ax.set_xlabel("x"); ax.set_ylabel("y (to the base)"); ax.set_zlabel("z (joint2 axis)")
    ax.set_title("with the link2 bracket (blue)" if ctx else "mock-up")
fig.suptitle("Arm joint2 HX-35H mock-up (rigid, 0 rad): case + horn dia 20 (z+) + horn dia 19 (z-), M2 pilots")
fig.tight_layout(); fig.savefig(HERE / "arm_j2_mock_preview.png", dpi=80, facecolor="white")
