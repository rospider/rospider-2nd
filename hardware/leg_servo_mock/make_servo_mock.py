#!/usr/bin/env python3
"""Rigid HX-35H leg servo mock-up: one printed piece, case + both horn discs, no rotation.

User (12/08): print a mock-up of the leg motor with the round horns on both ends, screw holes on them so the
existing brackets screw on, not turning, strongly reinforced; use the vendor meshes and official data.

Sources (nothing measured on the real servo):
  - official size: HX-35H 45.2 x 24.7 x 35 mm (Robotshop listing); 35.7 with the rear stub in the CAD.
  - vendor CAD (local/archive/hiwonder-rospider .../meshes/body, internal, not in git): femur_LF holds the servo case as
    its own solid (45.2 x 24.7 x 35.7, axis z through the origin, 10.1 mm from the near end); coxa_LF holds that
    joint's two horn discs (dia 19.5; 5.0 thick on the output side, 3.5 on the rear), moved into the femur frame by
    the URDF femur joint (xyz 45.042, -0.527, 1.128 mm, rpy -pi/2 0 0). Horn holes: 8 x dia 1.77 on a 14 mm circle,
    45 deg apart (the 4 cross holes at 0/90/180/270 are among them). Case mount holes: 4 on each z face at
    (8.3, +-10.25) and (32.75, +-10.1) (dia 1.58 / 2.16 in the CAD).
  This is the femur / tibia servo (12 of the 18). The coxa joint uses other horns (dia 20 x 5.8 and 19 x 5.5).

The piece:
  - the case's outer envelope from the CAD (sliced every 0.25 mm, every outer loop filled: no cavities; a slab is
    kept only where both its ends are solid, so it never passes a face) united with the CAD case itself,
  - the two horn discs, dia 19.5, from the case to the face the bracket's ear sits on (the CAD horn's flat face;
    its bounding box goes 0.5 mm further only with hub and boss features that sit in the ear's holes), joined to
    the case by full dia 19.5 necks (the 0.5 mm gaps filled),
  - 8 M2 pilot holes in each horn (dia 1.8, 8 mm deep from the horn face: room for longer screws),
  - M2 pilot holes in the case's z faces (dia 1.8) for the brackets that hold the case: 6 mm deep at x 8.3 (4);
  - the four corner holes of the vendor case right through top to bottom (dia 1.8): x 32.75 (also the bracket's
    mount holes) and x -7.1 (the vendor case's assembly screws), 12/10.
  - FREEZE_RAD: the joint angle it holds. The horn's hole pattern is turned by -FREEZE_RAD about the axis (the horn
    belongs to the parent link, the case to the child). 0 = the CAD pose; with 8 holes any 45 deg step also fits.
Print solid (100 % infill or 6+ walls): the piece carries the leg's full load through the necks.

Run (Isaac container, manifold3d in data/pydeps):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/leg_servo_mock/make_servo_mock.py'
"""
import json
import math
import struct
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold, Mesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARC = ROOT / "local/archive/hiwonder-rospider/src/simulations/rospider_description/meshes/body"
FREEZE_RAD = 0.0
PILOT_D = 1.8          # M2 self-tapping into PLA (a small round hole prints small)
HORN_SCREW_DEPTH = 8.0
CASE_SCREW_DEPTH = 6.0
SEG = 96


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


def solid(u, F):
    return Manifold(Mesh(vert_properties=np.array(u, dtype=np.float32, order="C", copy=True), tri_verts=np.array(F, dtype=np.uint32, order="C", copy=True)))


def pick(parts, size, tol=0.6):
    out = []
    for u, F in parts:
        P = u[F.ravel()]
        if np.all(np.abs((P.max(0) - P.min(0)) - np.array(size)) < tol):
            out.append(solid(u, F))
    return out


def cyl(c, r, z0, z1):
    return Manifold.cylinder(z1 - z0, r, r, SEG).translate([c[0], c[1], z0])


# ---- vendor geometry in the femur joint frame (servo axis z)
fem, cox = components(load("femur_LF")), components(load("coxa_LF"))
case = pick(fem, (45.2, 24.7, 35.7))[0]
R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)          # coxa -> femur: x_f = R^T (x_c - p)
P0 = np.array([45.042, -0.52682, 1.1277])
horn_cad = {}
for name, size in (("A", (19.5, 5.0, 19.5)), ("B", (19.5, 3.5, 19.5))):
    m = pick(cox, size)[0]; mm = m.to_mesh(); V = np.asarray(mm.vert_properties)[:, :3]
    Vf = (V - P0) @ R
    horn_cad[name] = Manifold(Mesh(vert_properties=np.array(Vf, dtype=np.float32, order="C", copy=True), tri_verts=np.array(mm.tri_verts, dtype=np.uint32, order="C", copy=True)))
bbA, bbB, bbC = horn_cad["A"].bounding_box(), horn_cad["B"].bounding_box(), case.bounding_box()
HORN_R = 9.75
# the coxa link's U bracket (its ears hold the two horns), in the femur frame
bracket = None
for u, F in cox:
    Pb = u[F.ravel()]
    if (Pb.max(0) - Pb.min(0))[0] > 60:
        bracket = solid((u - P0) @ R, F)
# the horns' flat faces are where the bracket's ears start: the horn's bounding box reaches 0.5 mm further only
# with small features (hub, screw bosses) that sit in the ear's holes. A full disc to the bounding box overlapped
# the ears by 113 mm3 on each side, so the discs end at the ears.
_ear_a = (bracket ^ Manifold.cylinder(12.0, HORN_R, HORN_R, SEG).translate([0, 0, -26.0])).bounding_box()
_ear_b = (bracket ^ Manifold.cylinder(12.0, HORN_R, HORN_R, SEG).translate([0, 0, 14.0])).bounding_box()
ZA = (round(_ear_a[5], 3), bbA[5])     # output horn: outer face on the ear (CAD -18.54), inner face
ZB = (bbB[2], round(_ear_b[2], 3))     # rear horn: inner face, outer face on the ear (CAD 19.55)

# ---- case envelope: every outer loop of every 0.25 mm slice, filled
STEP = 0.25


def filled(zs):
    """the slice at zs with every outer loop filled (no cavities)"""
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
    cs = filled(z + 0.01) ^ filled(zz - 0.01)      # solid at both ends of the slab: never past a face
    if cs.area() > 0.05:
        env.append(Manifold.extrude(cs, zz - z).translate([0, 0, z]))
    z = zz

acc = env[0]
for e in env[1:]:
    acc = acc + e
envelope = acc + case      # + the CAD case itself: thin plates between two slices are kept

# ---- horns and necks (full dia 19.5 between the horn and the case body)
z_case_lo = -13.5      # the case's main face near the axis on the output side (CAD slice)
z_case_hi = 15.0       # ... and on the rear side
piece = envelope + cyl((0, 0), HORN_R, ZA[0], z_case_lo + 1.0) + cyl((0, 0), HORN_R, z_case_hi - 1.0, ZB[1])

# ---- holes
holes = []
for k in range(8):
    a = math.radians(45 * k) - FREEZE_RAD
    c = (7.0 * math.cos(a), 7.0 * math.sin(a))
    holes.append(cyl(c, PILOT_D / 2, ZA[0] - 1, ZA[0] + HORN_SCREW_DEPTH))
    holes.append(cyl(c, PILOT_D / 2, ZB[1] - HORN_SCREW_DEPTH, ZB[1] + 1))


def face_z(xy, top):
    """the envelope's face height at (x, y): probe a thin column"""
    col = cyl(xy, 0.3, bbC[2] - 1, bbC[5] + 1) ^ envelope
    b = col.bounding_box()
    return b[5] if top else b[2]


CASE_HOLES = [(8.3, 10.25), (8.3, -10.25), (32.75, 10.1), (32.75, -10.1)]
# 12/10: the case's four corner holes go right through, top face to bottom face. The vendor case has four long
# holes there (its own assembly screws: dia 2.16, 1.57 near the rear face, a 3.44 counterbore at the output end of
# the axis-side pair). The far-end pair are also the bracket's mount holes; the axis-side pair (-7.1, +-9.4) were
# left solid before. A teammate asked for the far pair through (slicer screenshot), then the user for the near pair.
CASE_THROUGH = [(32.75, 10.1), (32.75, -10.1), (-7.1, 9.4), (-7.1, -9.4)]
case_faces = {}
for xy in CASE_HOLES + [xy for xy in CASE_THROUGH if xy not in CASE_HOLES]:
    zt, zb = face_z(xy, True), face_z(xy, False)
    case_faces[str(xy)] = (round(zt, 2), round(zb, 2))
    if xy in CASE_THROUGH:
        holes.append(cyl(xy, PILOT_D / 2, zb - 1, zt + 1))
        continue
    holes.append(cyl(xy, PILOT_D / 2, zt - CASE_SCREW_DEPTH, zt + 1))
    holes.append(cyl(xy, PILOT_D / 2, zb - 1, zb + CASE_SCREW_DEPTH))
for h in holes:
    piece = piece - h
# the 0.25 mm slabs leave ~143k triangles (7 MB); drop the vertices that move the surface by < 0.005 mm.
# Rebuilt from bare vertices first: the per-face origin IDs of the boolean inputs stop simplify() merging across them.
SIMPLIFY_MM = 0.005
_mm = piece.to_mesh()
piece = Manifold(Mesh(vert_properties=np.array(np.asarray(_mm.vert_properties)[:, :3], dtype=np.float32, order="C", copy=True),
                      tri_verts=np.array(_mm.tri_verts, dtype=np.uint32, order="C", copy=True))).simplify(SIMPLIFY_MM)


def write_stl(m, path, header):
    mm = m.to_mesh(); V = np.asarray(mm.vert_properties)[:, :3]; F = np.asarray(mm.tri_verts)
    T = V[F]; N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(F), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = N, T
    path.write_bytes(header.encode()[:80].ljust(80, b" ") + struct.pack("<I", len(F)) + rec.tobytes())


write_stl(piece, HERE / "hx35h_mock.stl", "ROSpider HX-35H leg servo mock-up (rigid), femur joint frame, mm")

# ---- checks against the vendor parts round it (CAD pose = FREEZE_RAD 0)
others_f = [solid(u, F) for u, F in fem]
others_c = []
for u, F in cox:
    Vf = (u - P0) @ R
    others_c.append(solid(Vf, F))
ov = {}
for tag, group in (("femur link parts", others_f), ("coxa link parts (horns excluded)", others_c)):
    for i, m in enumerate(group):
        b = m.bounding_box(); size = np.round(np.array(b[3:]) - np.array(b[:3]), 1)
        if m.status().name != "NoError" or m.volume() <= 0:
            continue
        if tag.startswith("femur") and np.allclose(size, [45.2, 24.7, 35.7], atol=0.6):
            continue                      # the real case itself
        if tag.startswith("coxa") and False and (np.allclose(size, [19.5, 19.5, 5.0], atol=0.6) or np.allclose(size, [19.5, 19.5, 3.5], atol=0.6)):
            continue                      # the real horns (in the femur frame their thin axis is z)
        v = (piece ^ m).volume()
        if v > 0.01:
            ov[f"{tag} #{i} size {size.tolist()}"] = round(v, 2)
out = {
    "piece": {"volume_cm3": round(piece.volume() / 1000, 2), "mass_g_PLA_solid": round(piece.volume() / 1000 * 1.24, 1),
              "bbox_mm": [round(v, 2) for v in piece.bounding_box()], "status": str(piece.status())},
    "horn_output": {"dia": 19.5, "z": [round(v, 2) for v in ZA], "outer_face_z": round(ZA[0], 2)},
    "horn_rear": {"dia": 19.5, "z": [round(v, 2) for v in ZB], "outer_face_z": round(ZB[1], 2)},
    "horn_holes": f"8 x dia {PILOT_D} pilot, {HORN_SCREW_DEPTH} deep, 14 mm circle, every 45 deg, turned by {-FREEZE_RAD:.3f} rad",
    "case_holes (x, y): (top face z, bottom face z)": case_faces,
    "case_holes_through": [str(xy) for xy in CASE_THROUGH],
    "freeze_rad": FREEZE_RAD,
    "overlap_with_vendor_parts_mm3 (contact faces give small numbers)": ov or "none",
    "envelope_vs_cad_case_mm3 (case - envelope, should be ~0)": round((case - envelope).volume(), 2),
}
(HERE / "hx35h_mock.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- picture
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
mm = piece.to_mesh(); T = np.asarray(mm.vert_properties)[:, :3][np.asarray(mm.tri_verts)]
N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
fig = plt.figure(figsize=(15, 5))
for i, (el, az) in enumerate(((25, -60), (25, 120), (-35, -60))):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    e, a_ = math.radians(el), math.radians(az); L = np.array([math.cos(e) * math.cos(a_), math.cos(e) * math.sin(a_), math.sin(e)])
    sh = 0.35 + 0.6 * np.clip(N @ L, 0, 1)
    ax.add_collection3d(Poly3DCollection(T, facecolors=np.c_[sh, sh, sh * 0.9], edgecolors="none"))
    ax.set_xlim(-15, 40); ax.set_ylim(-27.5, 27.5); ax.set_zlim(-27.5, 27.5); ax.view_init(el, az)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z (servo axis)")
fig.suptitle("HX-35H leg servo mock-up (rigid): case + output horn (z-) + rear horn (z+), M2 pilots")
fig.tight_layout(); fig.savefig(HERE / "hx35h_mock_preview.png", dpi=80, facecolor="white")
