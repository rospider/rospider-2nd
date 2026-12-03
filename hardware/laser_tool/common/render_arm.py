#!/usr/bin/env python3
"""The arm (manipulator) with the gripper's finger links removed, from the URDF and the vendor's meshes.

Kept: link1..link5, gripper_link (palm frame + gripper servo), r_link (the servo's crank, screwed
to its horn), the camera (camera_connect_link, depth_cam_link). Removed: l_link, r_in_link,
l_in_link, r_out_link, l_out_link.

  python3 hardware/laser_tool/common/render_arm.py          (ROS container, repository root)

Writes arm_no_fingers.png (four views + the camera's own view) and arm_no_fingers.stl (base_link
frame, mm, the same pose) next to this file. Pose: the walking arm pose (hardware.yaml
arm_walk_pulses: joint1..5 = 500, 810, 180, 150, 500; 500 = 0 rad, 240 deg / 1000) and the
crank at the vendor default (r_joint 0).
"""
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src/rsp_arm"))
from rsp_arm.kinematics import _axis_rot, _rpy  # noqa: E402

MESH = str(ROOT / "third_party/hiwonder-rospider/src/simulations/rospider_description") + "/"
root = ET.parse(ROOT / "src/rsp_description/urdf/rospider.urdf").getroot()
links = {l.get("name"): l for l in root.findall("link")}
joints = {j.find("child").get("link"): j for j in root.findall("joint")}

RPT = math.radians(240.0) / 1000
Q = {"joint1": 500, "joint2": 810, "joint3": 180, "joint4": 150, "joint5": 500}
Q = {k: (v - 500) * RPT for k, v in Q.items()}
Q["r_joint"] = 0.0
PARTS = {  # link: (colour, label)
    "link1": ("#9aa3ad", "arm"), "link2": ("#9aa3ad", "arm"), "link3": ("#9aa3ad", "arm"), "link4": ("#9aa3ad", "arm"),
    "link5": ("#9aa3ad", "arm"), "gripper_link": ("#5b6470", "palm + gripper servo (ID 24)"),
    "r_link": ("#2f6fb5", "crank on the servo horn (r_link)"), "camera_connect_link": ("#e8792b", "camera"),
    "depth_cam_link": ("#e8792b", "camera"),
}


def stl(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(float)


def origin(el):
    o = el.find("origin")
    T = np.eye(4)
    if o is not None:
        T[:3, :3] = _rpy(*[float(x) for x in (o.get("rpy") or "0 0 0").split()])
        T[:3, 3] = [float(x) for x in (o.get("xyz") or "0 0 0").split()]
    return T


def pose(link):
    """base_link -> link at the pose Q."""
    if link == "base_link" or link not in joints:
        return np.eye(4)
    j = joints[link]
    T = origin(j)
    if j.get("type") in ("revolute", "continuous"):
        a = np.array([float(x) for x in j.find("axis").get("xyz").split()])
        R = np.eye(4)
        R[:3, :3] = _axis_rot(a / np.linalg.norm(a), Q.get(j.get("name"), 0.0))
        T = T @ R
    return pose(j.find("parent").get("link")) @ T


def mesh(link):
    v = links[link].find("visual")
    f = v.find("geometry/mesh").get("filename").replace("package://rospider_description/", MESH)
    tri = stl(f) @ origin(v)[:3, :3].T + origin(v)[:3, 3]
    T = pose(link)
    return (tri @ T[:3, :3].T + T[:3, 3]) * 1000.0                     # base_link frame, mm


tris = {ln: mesh(ln) for ln in PARTS}
allv = np.concatenate([t.reshape(-1, 3) for t in tris.values()])

# camera and tool axes (base_link, mm)
Tc, Tg = pose("depth_cam_frame"), pose("gripper_link")
cam_p, cam_z = Tc[:3, 3] * 1000, Tc[:3, 2]
tool_p, tool_z = Tg[:3, 3] * 1000, Tg[:3, 2]

# ---- STL out
with open(HERE / "arm_no_fingers.stl", "wb") as f:
    t = np.concatenate(list(tris.values())).astype(np.float32)
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    f.write(b"ROSpider arm, gripper fingers removed, base_link mm".ljust(80, b" "))
    f.write(struct.pack("<I", len(t)))
    for nn, tt in zip(nrm, t):
        f.write(struct.pack("<12fH", *nn, *tt.reshape(-1), 0))


# ---- shaded orthographic views (painter's algorithm, light from the viewer's upper left)
def view(ax, R, title):
    """R: rows = screen right, screen up, toward the viewer (base_link directions)."""
    polys, cols, depth = [], [], []
    light = np.array([-0.4, 0.5, 0.77])
    for ln, t in tris.items():
        p = t @ R.T
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        face = n[:, 2] > 0
        shade = 0.35 + 0.65 * np.clip(n[face] @ light, 0, 1)
        base = np.array(matplotlib.colors.to_rgb(PARTS[ln][0]))
        polys.append(p[face][:, :, :2]); depth.append(p[face][:, :, 2].mean(1))
        cols.append(np.clip(base[None, :] * shade[:, None], 0, 1))
    P, C, D = np.concatenate(polys), np.concatenate(cols), np.concatenate(depth)
    o = np.argsort(D)
    ax.add_collection(PolyCollection(P[o], facecolors=C[o], edgecolors=C[o], linewidths=0.15))
    for p0, d, col, lab in ((cam_p, cam_z, "#e8792b", "camera view"), (tool_p, tool_z, "#1d9a4a", "tool axis (gripper z)")):
        a, b = R @ p0, R @ (p0 + 120 * d)
        ax.annotate("", xy=b[:2], xytext=a[:2], arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        ax.text(*b[:2], " " + lab, color=col, fontsize=8)
    lo, hi = (allv @ R.T).min(0), (allv @ R.T).max(0)
    pad = 40
    ax.set_xlim(lo[0] - pad, hi[0] + 130); ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.25)


def rot(right, up):
    right, up = np.asarray(right, float), np.asarray(up, float)
    return np.stack([right, up, np.cross(right, up)])


fig, axs = plt.subplots(2, 2, figsize=(15, 12))
view(axs[0, 0], rot([1, 0, 0], [0, 0, 1]), "side (robot's left side, x forward to the right)")
view(axs[0, 1], rot([0, -1, 0], [0, 0, 1]), "from the front of the robot")
view(axs[1, 0], rot([1, 0, 0], [0, 1, 0]), "from above (x forward to the right)")
iso = rot(np.array([0.8, -0.6, 0.0]), np.array([0.28, 0.37, 0.88]) / np.linalg.norm([0.28, 0.37, 0.88]))
iso[1] = np.cross(iso[2] * 0 + np.cross(iso[0], [0, 0, 1]) * -1, iso[0]) if False else iso[1]
view(axs[1, 1], np.stack([iso[0], np.cross(np.cross(iso[0], [0.28, 0.37, 0.88]), iso[0]) / np.linalg.norm(np.cross(np.cross(iso[0], [0.28, 0.37, 0.88]), iso[0])),
                          np.cross(iso[0], np.cross(np.cross(iso[0], [0.28, 0.37, 0.88]), iso[0]) / np.linalg.norm(np.cross(np.cross(iso[0], [0.28, 0.37, 0.88]), iso[0])))]),
     "oblique, from the front right above")
handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in {(v[0], v[1]) for v in PARTS.values()}]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=10)
fig.suptitle("ROSpider arm with the gripper's finger links removed (URDF + vendor meshes; walking arm pose, crank at 0 rad).  base_link frame, mm", fontsize=12)
fig.savefig(HERE / "arm_no_fingers.png", dpi=100, bbox_inches="tight", facecolor="white")

# ---- what the camera sees of its own arm (as check_v1: 640 x 400, 73.8 deg across)
W, H, HFOV = 640, 400, 1.288
F = W / 2 / math.tan(HFOV / 2)
Ti = np.linalg.inv(Tc)
fig2, ax = plt.subplots(figsize=(8, 5))
polys, cols, depth = [], [], []
for ln, t in tris.items():
    if ln in ("camera_connect_link", "depth_cam_link"):
        continue
    p = (t / 1000.0) @ Ti[:3, :3].T + Ti[:3, 3]
    keep = (p[:, :, 2] > 0.005).all(1)
    p = p[keep]
    uv = np.stack([F * p[:, :, 0] / p[:, :, 2] + W / 2, F * p[:, :, 1] / p[:, :, 2] + H / 2], -1)
    polys.append(uv); depth.append(-p[:, :, 2].mean(1)); cols += [PARTS[ln][0]] * len(uv)
P, D = np.concatenate(polys), np.concatenate(depth)
o = np.argsort(D)
ax.add_collection(PolyCollection(P[o], facecolors=np.array(cols)[o], edgecolors="none", alpha=0.95))
tp = Ti @ np.append(tool_p / 1000.0 + 0.2 * tool_z, 1.0)
ax.plot(F * tp[0] / tp[2] + W / 2, F * tp[1] / tp[2] + H / 2, "x", color="#1d9a4a", ms=10)
ax.text(F * tp[0] / tp[2] + W / 2 + 6, F * tp[1] / tp[2] + H / 2, "tool axis, 200 mm ahead", color="#1d9a4a", fontsize=8)
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal")
ax.set_title("the arm camera's picture of its own gripper (640 x 400)", fontsize=10)
fig2.savefig(HERE / "arm_no_fingers_camera.png", dpi=100, bbox_inches="tight", facecolor="white")
print("camera at", cam_p.round(1), "looking", cam_z.round(3), "; tool origin", tool_p.round(1), "axis", tool_z.round(3))
print("wrote arm_no_fingers.png, arm_no_fingers_camera.png, arm_no_fingers.stl")
