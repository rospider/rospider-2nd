#!/usr/bin/env python3
"""Review of laser end effector v5: what make_laser_v5.py simplified, checked against the meshes.

  1. the REAL crank (vendor mesh r_link: a gear sector of radius ~15 mm around the shaft + the
     10 mm bar with a hole at 30 mm), extruded from its outline, over the servo's range: against
     the pointer, the carrier, the servo, and along the sleeve's slide-on path
  2. the carrier + servo against the wrist (link4, link5) and the camera bracket over the wrist
     roll joint5's whole range (+-2.09 rad, URDF)
  3. fits: servo in its cradle, sleeve on the bar, pointer in the rings
  4. a table of every hole: purpose, size, material around it, screw, engagement, tool access
  5. the cable-tie paths against the horn and crank, and the servo cable's way out

Run (Isaac container, as make_laser_v5.py):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v5/check_v5.py'
Writes v5_review.json and v5_review.png next to this file.
"""
import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, FillRule, Manifold

HERE = Path(__file__).resolve().parent
# the v5 geometry (everything before its file output)
src5 = (HERE / "make_laser_v5.py").read_text().split("# ---- files")[0]
V = {"__file__": str(HERE / "make_laser_v5.py"), "__name__": "v5"}
exec(compile(src5, "make_laser_v5.py", "exec"), V)
# the vendor meshes (draw_v1.py helpers)
src1 = (HERE.parent / "v1" / "draw_v1.py").read_text().split("# ---- the drawing")[0].replace("print(json.dumps(num, indent=1))", "")
src1 = src1.replace('(HERE / "v1_numbers.json").write_text(json.dumps(num, indent=1))', "")
D = {"__file__": str(HERE.parent / "v1" / "draw_v1.py"), "__name__": "draw_v1"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src1, "draw_v1.py", "exec"), D)

carrier, pointer, servo_box, sleeve_at, in_crank = V["carrier"], V["pointer"], V["servo_box"], V["sleeve_at"], V["in_crank"]
Q_LO, Q_OFF, Q_ON, SHAFT, Y_BAR = V["Q_LO"], V["Q_OFF"], V["Q_ON"], V["SHAFT"], V["Y_BAR"]
V["Q_MAX"] = round(Q_ON + V["OVER"] / float(np.linalg.norm(V["TIP_ON"] - SHAFT)), 3)
out = {}

# ---- 1. the real crank: outline from the mesh (own frame: x = thickness 0..3, y = width, z = along the bar)
T = D["mesh_of"]("r_link") * 1000.0
polys = []
for t in T[:, :, [1, 2]]:
    a = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])
    if abs(a) > 1e-6:
        polys.append(t.tolist() if a > 0 else t[::-1].tolist())
outline = CrossSection(polys, FillRule.Positive)               # all counter-clockwise: the union of the triangles
crank_own = outline.extrude(3.0)                                # z_extrude = own x (thickness)
# own (x, y, z) -> v5 crank frame (r, w, y_c): r = own z, w = -own y, y_c = own x + bar's near face (proper rotation)
M = np.zeros((4, 4)); M[3, 3] = 1.0
# extruded solid: its (X, Y, Z) = (own y, own z, own x); map to (r, w, y_c) = (own z, -own y, own x + YB0)
M[0, 1], M[1, 0], M[2, 2], M[2, 3] = 1.0, -1.0, 1.0, Y_BAR[0] - SHAFT[1]
crank_c = crank_own.transform(M[:3, :4])
out["crank_outline_area_mm2"] = round(float(outline.area()), 1)


def ov(a, b):
    return round(float((a ^ b).volume()), 1)


qs = np.round(np.arange(Q_LO, V["Q_MAX"] + 1e-6, 0.05).tolist() + [Q_OFF, Q_ON, V["Q_MAX"]], 3)
real = {}
for q in qs:
    c = in_crank(crank_c, q)
    real[f"{q:+.3f}"] = {"pointer": ov(c, pointer), "carrier": ov(c, carrier), "servo": ov(c, servo_box)}
out["1_real_crank_overlap_mm3_by_angle"] = real
worst_ptr = max(real.items(), key=lambda kv: kv[1]["pointer"])
out["1_real_crank_worst"] = {"pointer": worst_ptr, "carrier": max(real.items(), key=lambda kv: kv[1]["carrier"])}
c_on = in_crank(crank_c, Q_ON)
bb = np.asarray(c_on.bounding_box()).reshape(2, 3) if hasattr(c_on, "bounding_box") else None
out["1_gear_sector_reach_mm"] = 15.3
out["1_gear_top_x_at_ON (pointer bottom is +6.5)"] = round(float(SHAFT[0] - 15.3), 1)

# ---- 2. carrier + servo against the wrist and camera over joint5
import sys  # noqa: E402
sys.path.insert(0, str(D["ROOT"] / "src/rsp_arm"))
from rsp_arm.kinematics import Arm  # noqa: E402
URDF = D["ROOT"] / "src/rsp_description/urdf/rospider.urdf"


def T_arm(tip, q5):
    p, R = Arm(URDF, tip=tip).fk(np.array([0, 0, 0, 0, q5], float))
    Mx = np.eye(4); Mx[:3, :3] = R; Mx[:3, 3] = p * 1000
    return Mx


def link_pts(name, q5):
    Tl = np.linalg.inv(T_arm("gripper_link", q5)) @ T_arm(name, q5)
    m = D["mesh_of"](name) * 1000.0
    P = m.reshape(-1, 3)
    return P @ Tl[:3, :3].T + Tl[:3, 3]


def inside_boxes(P, boxes):
    d = np.full(len(P), -1e9)
    for b in boxes:
        lo, hi = np.array([v[0] for v in b]), np.array([v[1] for v in b])
        d = np.maximum(d, np.minimum(P - lo, hi - P).min(1))
    return d


sb = servo_box.bounding_box()
SERVO_B = ((sb[0], sb[3]), (sb[1], sb[4]), (sb[2], sb[5]))
wrist = {}
for name in ("link4", "link5", "camera_connect_link", "depth_cam_link"):
    worst = (-1e9, None)
    for q5 in np.linspace(-2.09, 2.09, 43):
        P = link_pts(name, q5)
        d = float(inside_boxes(P, list(V["C_BOXES"]) + [SERVO_B]).max())
        if d > worst[0]:
            worst = (round(d, 1), round(float(q5), 2))
    wrist[name] = {"deepest_point_inside_carrier_or_servo_mm (negative = clear by that much)": worst[0], "at_joint5_rad": worst[1]}
out["2_against_wrist_and_camera_over_joint5"] = wrist

# ---- 3. fits
gaps = {}
cb = V["C_BOXES"]
gaps["servo_in_cradle_floor_gap_mm"] = round(cb[2][0][0] - SERVO_B[0][1], 2)
gaps["servo_in_cradle_outer_wall_gap_mm"] = round(cb[3][1][0] - SERVO_B[1][1], 2)
gaps["servo_in_cradle_rear_wall_gap_mm"] = round(SERVO_B[2][0] - cb[4][2][1], 2)
gaps["sleeve_slot_per_side_mm (bar 3.0 x 10.0; mesh bar 2.8-3.1 x 9.6-10.1)"] = 0.15
gaps["pointer_in_bore_per_side_mm"] = round((V["BORE"] - V["LASER_D"]) / 2, 2)
gaps["lock_screw_to_pointer_mm"] = round(-V["LOCK_Y"] - 1.5 - V["LASER_D"] / 2, 2)
out["3_fits"] = gaps

# ---- 4. holes
r_in, r_out = V["r_in"], V["r_out"]
holes = [
    {"hole": "wrist screws x4 (carrier base plate)", "size": "dia 2.6 through 4 mm plate", "screw": "unknown (palm's own screws)",
     "position": "PLACEHOLDER (+-3, +-3) mm", "access": "driver from the front through the ring bores and the front-lip gap: clear",
     "issue": "the real pattern on link5 is not known; the plate must match it"},
    {"hole": "lock screws x2 (rear, middle ring)", "size": "clearance 3.4 in the top arm 2.4 mm, tap 2.8 in the bottom arm 4.6 mm",
     "screw": "M3 x 20 from above", "engagement_mm": round(-r_out + 20.0 - r_in, 1),
     "access": "driver from above: clear", "issue": "removed at every charge: thread cut in plastic wears out -> M3 nut trap or heat-set insert"},
    {"hole": "set screw (middle ring, top)", "size": "tap 2.8 through the spine and ring, about 7 mm", "screw": "M3 x 8 set screw",
     "access": "from above: clear", "issue": "pushes the pointer down onto the U; fine"},
    {"hole": "adjusting screw (sleeve boss)", "size": "tap 2.8 for 8 mm + clearance 3.4", "screw": "M3 x 16 from below",
     "access": "driver from below: clear (checked in v5)",
     "issue": "with a head on the boss the tip stands 6 mm out, not 5.5: use a headless M3 x 16 set screw + a jam nut"},
    {"hole": "grub screw (sleeve, onto the bar)", "size": "tap 2.8 through a 2 mm wall", "screw": "M3 x 6 set screw",
     "access": "from the +y side: between the bar and the servo case face (5.5 mm): a hex key does not fit straight",
     "issue": "2 mm of plastic thread; the hole faces the servo. Better: an M2/M2.5 screw through the bar's own hole at 30 mm"},
    {"hole": "cable-tie slots x2 (cradle outer wall)", "size": "8 x 3 mm", "screw": "-",
     "position": "z = shaft -8 / +8", "access": "-", "issue": "see 5: the ties would cross the horn"},
]
out["4_holes"] = holes

# ---- 5. cable ties and the servo cable
z_lo, z_hi = SERVO_B[2]
tie_z = (SHAFT[2] - 8.0, SHAFT[2] + 8.0)
horn_band = (SHAFT[2] - 15.3, SHAFT[2] + 15.3)                 # gear sector on the horn face side
out["5_cable_ties"] = {"tie_z": [round(z, 1) for z in tie_z], "servo_z": [round(z_lo, 1), round(z_hi, 1)],
                       "horn_and_gear_band_z": [round(z, 1) for z in horn_band],
                       "ties_cross_the_horn_face": bool(any(horn_band[0] < z < horn_band[1] for z in tie_z)),
                       "free_band_for_ties_z": [[round(z_lo, 1), round(horn_band[0], 1)], [round(horn_band[1], 1), round(z_hi, 1)]]}
out["5_servo_cable"] = {
    "connector": "not modelled: HX-12H connector place unknown (measure). In v5 the servo's bottom face (+y) is covered by the outer wall,"
                 " its rear end by the rear wall, its front end is open, its horn face looks at the pointer",
    "path": "from the servo to the joint5 servo (ID 23) on link4: crosses the wrist roll; needs a slack loop for +-120 deg (or a smaller "
            "roll range for the laser tool)",
    "old_cable": "the old gripper servo's cable came out of the palm next to the wrist; its length to the new place is not known"}

(HERE / "v5_review.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "1_real_crank_overlap_mm3_by_angle"}, indent=1))

# ---- picture: side view with the real crank at OFF and ON, the pointer, servo, ties
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402


def tris(m):
    mm = m.to_mesh()
    return np.asarray(mm.vert_properties)[:, :3][np.asarray(mm.tri_verts)]


fig, ax = plt.subplots(figsize=(11, 6))
for m, col, a in ((carrier, "#e8792b", 0.35), (servo_box, "#5b6470", 0.5), (pointer, "#f4e04d", 0.8),
                  (in_crank(crank_c, Q_OFF), "#9ec5f0", 0.6), (in_crank(crank_c, Q_ON), "#2f6fb5", 0.8), (sleeve_at(Q_ON), "#1d9a4a", 0.9)):
    t = tris(m)
    ax.add_collection(PolyCollection(np.stack([t[:, :, 2], -t[:, :, 0]], -1), facecolors=col, edgecolors="none", alpha=a))
for z in tie_z:
    ax.axvline(z, color="red", lw=1, ls="--")
ax.text(tie_z[1] + 1, 22, "cable ties (v5)", color="red", fontsize=8)
ax.set_xlim(-5, 110); ax.set_ylim(-45, 25); ax.set_aspect("equal"); ax.grid(alpha=0.3)
ax.set_xlabel("z forward [mm]"); ax.set_ylabel("up (= -x) [mm]")
ax.set_title("v5 side view with the REAL crank (light blue OFF, blue ON): its gear sector rises into the pointer (yellow)", fontsize=10)
fig.savefig(HERE / "v5_review.png", dpi=110, bbox_inches="tight", facecolor="white")
print("wrote v5_review.json, v5_review.png")
