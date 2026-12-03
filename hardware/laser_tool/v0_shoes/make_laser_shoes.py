#!/usr/bin/env python3
"""Laser pointer holder for the ROSpider gripper: two "shoes" that slip over the finger pads.

  right shoe  (pad on the -y side)  sleeve over the pad + a C-shaped tube that carries the laser
                                    pointer, parallel to the tool axis, 14 mm above it
  left shoe   (pad on the +y side)  sleeve over the pad + a ridge that reaches into the tube's slot

Closing the gripper to the ON angle brings the ridge onto the pointer's side button; opening it by
about 0.1 rad releases the button. The pointer stays in the right shoe either way.
(The same idea as the gripper-operated laser switch of the user's irc2026 arm; the parts are new.)

Run (needs manifold3d and matplotlib; both are in data/pydeps / the Isaac image's Python):
  cd docker && docker compose --profile isaac run --rm -T isaac bash -lc \\
    'PYTHONPATH=/home/dev/rospider/data/pydeps $ISAAC_PY /home/dev/rospider/hardware/laser_tool/v0_shoes/make_laser_shoes.py'
Writes next to this file: shoe_right.stl, shoe_left.stl, fit_coupon.stl, preview.png, dimensions.json.

Frame of every number here: the URDF's `gripper_link` (z along the tool axis away from the wrist,
y the direction the fingers close in, x toward the gripper's servo), millimetres, with the gripper
at the ON angle. The parts are written to the STL files in this frame, so they can be laid over
the URDF meshes; turn them in the slicer (see README).

WHERE THE NUMBERS COME FROM. Finger pads: the vendor's meshes (r_out_link.STL through the URDF,
measured with data/tmp/grip_geom.py on 2026-12-01), NOT the real gripper. Laser pointer: 13 mm
across and 90 mm long, the nominal size in irc2026 config/laser_tool_assembly.json, which itself
says "require physical measurement". irc2026's printed clamp for it has a 14.0 mm bore, and its jaw
meets the pointer's side 75-85 mm behind the front end in the nominal assembly (archive/scripts/
render_ee_assembly.py), so the button is taken to be a side button near the tail; its exact place
and travel are not recorded there (config/laser_pointer.json: "mechanism_measured": false).
Nothing here has been printed or fitted. Print fit_coupon.stl first.
"""
import json
import struct
from pathlib import Path

import numpy as np
from manifold3d import Manifold

HERE = Path(__file__).resolve().parent

# ---- measured on the meshes (gripper at the ON angle: pads 13 mm apart, r_joint = -0.43 rad)
PAD_X = (-6.1, 3.1)        # pad thickness, across the closing direction
PAD_Y = (6.6, 18.3)        # pad from its inner face to its outer face (left pad; the right one is mirrored)
PAD_Z = (91.0, 107.2)      # the plain end of the pad; behind 91 the linkage bars sit on it
PALM_FRONT_Z = 56.2        # nothing of the tool may come behind this
LINKAGE_TOP_X = 3.3        # the fingers and bars lie below this

# ---- the laser pointer (nominal, to be measured)
LASER_D = 13.0
LASER_L = 90.0
BUTTON_PRESS = 0.8         # how far the ridge goes past the pointer's surface at the ON angle

# ---- choices
FIT = 0.25                 # clearance per side between a printed pocket and what goes in it
WALL = 1.6
TUBE_WALL = 2.4
TUBE_FIT = 0.5             # the tube's bore is LASER_D + 2 * TUBE_FIT = 14.0 mm: the bore of the clamp on irc2026's real
                           # end effector (hardware/end_effector/03_bracket_v6_print.stl, measured on the mesh), which holds this pointer
AXIS_X = 14.0              # the laser's axis above the tool axis: the tube clears the linkage by 1.4 mm and the left sleeve by 1.3 mm
TUBE_Z0 = 62.0             # rear of the tube; the pads move back 1.1 mm at the OFF angle
SLOT = 9.0                 # width of the tube's opening toward the left finger (less than LASER_D: the pointer cannot leave sideways)
RIDGE_H = 5.0              # the ridge's height (fits the slot with 2 mm to spare each side)
SEG = 96


def box(x, y, z):
    return Manifold.cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]).translate([x[0], y[0], z[0]])


def cyl_z(cx, cy, r, z):
    return Manifold.cylinder(z[1] - z[0], r, r, SEG).translate([cx, cy, z[0]])


def cyl_y(cx, cz, r, y):
    """Cylinder along y (for screw holes)."""
    return Manifold.cylinder(y[1] - y[0], r, r, 32).rotate([-90.0, 0.0, 0.0]).translate([cx, y[0], cz])


def sleeve(side: float):
    """Sleeve over one pad. side = +1 left (+y), -1 right (-y). Open at the back, closed at the tip."""
    y_in, y_out = PAD_Y[0] - FIT, PAD_Y[1] + FIT
    pocket = box((PAD_X[0] - FIT, PAD_X[1] + FIT), (y_in, y_out), (PAD_Z[0] - 1.0, PAD_Z[1] + FIT))
    outer = box((PAD_X[0] - FIT - WALL, PAD_X[1] + FIT + WALL), (y_in - WALL, y_out + WALL), (PAD_Z[0], PAD_Z[1] + FIT + WALL))
    s = outer - pocket
    # M3 clamp screw through the outer wall (self-tapping into a 2.8 mm hole) and a groove for a 3 mm cable tie
    s = s - cyl_y(-1.5, PAD_Z[0] + 8.0, 1.4, (y_out - 0.5, y_out + WALL + 0.5))
    groove = box((PAD_X[0] - FIT - WALL - 0.1, PAD_X[1] + FIT + WALL + 0.1), (y_in - WALL - 0.1, y_out + WALL + 0.1), (PAD_Z[0] + 1.5, PAD_Z[0] + 4.7))
    s = s - (groove - box((PAD_X[0] - FIT - WALL + 0.6, PAD_X[1] + FIT + WALL - 0.6), (y_in - WALL + 0.6, y_out + WALL - 0.6), (PAD_Z[0], PAD_Z[1] + 5)))
    return s if side > 0 else s.mirror([0.0, 1.0, 0.0])


def shoe_right():
    r_in, r_out = LASER_D / 2 + TUBE_FIT, LASER_D / 2 + TUBE_FIT + TUBE_WALL
    z1 = PAD_Z[1] + FIT + WALL
    tube = cyl_z(AXIS_X, 0.0, r_out, (TUBE_Z0, z1)) - cyl_z(AXIS_X, 0.0, r_in, (TUBE_Z0 + WALL, z1 + 1))
    tube = tube - cyl_z(AXIS_X, 0.0, 3.0, (TUBE_Z0 - 1, TUBE_Z0 + WALL + 1))               # hole in the end stop: push the pointer out, see the tail
    tube = tube - box((AXIS_X - SLOT / 2, AXIS_X + SLOT / 2), (0.0, r_out + 1), (TUBE_Z0 - 1, z1 + 1))   # the slot, toward +y
    # M3 screw from the top to hold the pointer (2.8 mm hole, a nylon-tipped or short screw)
    tube = tube - Manifold.cylinder(TUBE_WALL + 2, 1.4, 1.4, 32).rotate([0.0, 90.0, 0.0]).translate([AXIS_X + r_in - 1, 0.0, TUBE_Z0 + 18.0])
    top = PAD_X[1] + FIT + WALL
    web = box((top - 0.2, AXIS_X - 2.0), (-(PAD_Y[0] - FIT - WALL) - 5.0, -(PAD_Y[0] - FIT - WALL) + 3.0), (PAD_Z[0], z1))  # sleeve top up to the tube
    web = web - cyl_z(AXIS_X, 0.0, r_in, (TUBE_Z0, z1 + 1))
    return sleeve(-1.0) + tube + web


def shoe_left():
    z1 = PAD_Z[1] + FIT + WALL
    top = PAD_X[1] + FIT + WALL
    r_out = LASER_D / 2 + TUBE_FIT + TUBE_WALL
    y_col = (r_out + 1.2, PAD_Y[1] + FIT + WALL)                     # the column stays clear of the tube
    col = box((top - 0.2, AXIS_X + RIDGE_H / 2), y_col, (PAD_Z[0], z1))
    # the ridge pushes the pointer against the far wall of the bore; its near side is then here
    tip_y = -(LASER_D / 2 + TUBE_FIT) + LASER_D - BUTTON_PRESS
    ridge = box((AXIS_X - RIDGE_H / 2, AXIS_X + RIDGE_H / 2), (tip_y, y_col[0] + 0.5), (TUBE_Z0 + 4.0, z1))
    # round the face that meets the button
    nose = cyl_z(AXIS_X, tip_y + RIDGE_H / 2, RIDGE_H / 2, (TUBE_Z0 + 4.0, z1))
    ridge = (ridge - box((AXIS_X - RIDGE_H, AXIS_X + RIDGE_H), (tip_y - 1, tip_y + RIDGE_H / 2), (TUBE_Z0, z1 + 1))) + nose
    return sleeve(1.0) + col + ridge


def fit_coupon():
    """Ten minutes of printing before the real parts: a ring for the pointer and a pad pocket."""
    r_in = LASER_D / 2 + TUBE_FIT
    ring = cyl_z(0.0, 0.0, r_in + TUBE_WALL, (0.0, 8.0)) - cyl_z(0.0, 0.0, r_in, (-1.0, 9.0))
    ring = ring - box((-SLOT / 2, SLOT / 2), (0.0, r_in + TUBE_WALL + 1), (-1.0, 9.0))
    w, d = PAD_X[1] - PAD_X[0] + 2 * FIT, PAD_Y[1] - PAD_Y[0] + 2 * FIT
    pocket = box((14.0, 14.0 + w + 2 * WALL), (-d / 2 - WALL, d / 2 + WALL), (0.0, 8.0)) - box((14.0 + WALL, 14.0 + WALL + w), (-d / 2, d / 2), (WALL, 9.0))
    bridge = box((r_in + TUBE_WALL - 0.5, 14.5), (-2.0, 2.0), (0.0, 2.0))
    return ring + pocket + bridge


def write_stl(m: Manifold, path: Path) -> dict:
    mesh = m.to_mesh()
    v, t = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32), np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as f:
        f.write(b"ROSpider laser shoe, mm, gripper_link frame".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        for nn, tt in zip(n, tri):
            f.write(struct.pack("<12fH", *nn, *tt.reshape(-1), 0))
    lo, hi = v.min(0), v.max(0)
    return {"file": path.name, "triangles": int(len(tri)), "volume_cm3": round(m.volume() / 1000, 2),
            "size_mm": [round(float(x), 1) for x in hi - lo], "min_mm": [round(float(x), 1) for x in lo],
            "max_mm": [round(float(x), 1) for x in hi], "bodies": len(m.decompose()), "tris": tri}


def preview(parts: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    laser = cyl_z(AXIS_X, 0.0, LASER_D / 2, (TUBE_Z0 + WALL, TUBE_Z0 + WALL + LASER_L))
    pads = box(PAD_X, PAD_Y, (PAD_Z[0] - 6, PAD_Z[1])) + box(PAD_X, PAD_Y, (PAD_Z[0] - 6, PAD_Z[1])).mirror([0.0, 1.0, 0.0])
    palm = box((-5.0, 28.7), (-26.5, 26.5), (20.0, PALM_FRONT_Z))
    extra = {"laser": (laser, (0.15, 0.15, 0.15, 0.9)), "pads": (pads, (0.6, 0.6, 0.65, 0.5)), "palm": (palm, (0.75, 0.75, 0.8, 0.25))}
    fig = plt.figure(figsize=(15, 5.2))
    for k, (elev, azim, title) in enumerate(((22, -55, "from the left finger's side"), (0, 0, "from the front, along the beam (-z)"), (90, -90, "from above (+x): closing direction is y"))):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        for name, (m, col) in {**extra, "shoe_right": (parts["shoe_right"], (0.95, 0.55, 0.1, 1.0)), "shoe_left": (parts["shoe_left"], (0.1, 0.55, 0.95, 1.0))}.items():
            mesh = m.to_mesh()
            v, t = np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
            # show z (tool axis) to the right, y across, x up
            tri = v[t][:, :, [2, 1, 0]]
            ax.add_collection3d(Poly3DCollection(tri, facecolor=col, edgecolor=(0, 0, 0, 0.08), linewidth=0.1))
        ax.set_xlim(40, 160); ax.set_ylim(-60, 60); ax.set_zlim(-50, 70)
        ax.set_xlabel("z, tool axis [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("x [mm]")
        if k == 1:
            ax.view_init(elev=0, azim=0)
        else:
            ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=9)
        ax.set_box_aspect((120, 120, 120))
    fig.suptitle("Laser shoes v0 at the ON angle: right shoe (orange) carries the pointer (black), left shoe (blue) presses its button. "
                 "Grey: finger pads and palm as boxes.", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    parts = {"shoe_right": shoe_right(), "shoe_left": shoe_left(), "fit_coupon": fit_coupon()}
    info = {}
    for name, m in parts.items():
        d = write_stl(m, HERE / f"{name}.stl")
        d.pop("tris")
        info[name] = d
        print(name, d)
    # checks that need no printer
    right, left = parts["shoe_right"], parts["shoe_left"]
    laser = cyl_z(AXIS_X, -TUBE_FIT, LASER_D / 2, (TUBE_Z0 + WALL, TUBE_Z0 + WALL + LASER_L))   # pushed against the far wall
    linkage = box((-8.0, LINKAGE_TOP_X), (-50.0, 50.0), (PALM_FRONT_Z, PAD_Z[0] - 1.0))
    pads = box(PAD_X, PAD_Y, PAD_Z) + box(PAD_X, PAD_Y, PAD_Z).mirror([0.0, 1.0, 0.0])
    checks = {
        "shoes_overlap_at_ON_mm3": round((right ^ left).volume(), 2),
        "right_shoe_in_the_pointer_mm3": round((right ^ laser).volume(), 2),
        "left_ridge_in_the_pointer_mm3 (the press, should be small and not zero)": round((left ^ laser).volume(), 2),
        "shoes_in_the_linkage_zone_mm3": round(((right + left) ^ linkage).volume(), 2),
        "shoes_in_the_pads_mm3": round(((right + left) ^ pads).volume(), 2),
        "rear_of_tool_z_mm (palm front is %.1f)" % PALM_FRONT_Z: TUBE_Z0,
        "min_gap_between_shoes_mm": round(right.min_gap(left, 5.0), 2),
    }
    for k, v in checks.items():
        print("CHECK", k, v)
    info["checks"] = checks
    info["tool"] = {"frame": "gripper_link, mm, gripper at the ON angle",
                    "laser_axis_x": AXIS_X, "laser_axis_y": 0.0, "laser_exit_z": TUBE_Z0 + WALL + LASER_L,
                    "r_joint_on_rad": -0.43, "r_joint_off_rad": -0.33,
                    "note": "exit in link5's frame: z + 3.5 mm (URDF gripper_joint). Angles from the vendor meshes, not measured."}
    info["assumed"] = {"laser_diameter": LASER_D, "laser_length": LASER_L, "button_press": BUTTON_PRESS, "pad_x": PAD_X, "pad_y": PAD_Y, "pad_z": PAD_Z}
    (HERE / "dimensions.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    preview(parts, HERE / "preview.png")
