#!/usr/bin/env python3
"""Seam keypoint labels for REAL arm-camera pictures, from the depth picture taken with each one (12/17).

    ./rospider shell "python3 rl/scripts/weld_seam_real_labels.py --bags data/outputs/weld_real/bags \
        --out data/outputs/weld/realdata [--every 0.4] [--neg_bags weld_1217_210859]"

Per bag (a weld_follow.sh --record recording): colour pictures every --every s, each with the newest depth
picture (registered to the colour one, so one K) and the arm's commanded angles. The fillet is found in the
depth picture (rsp_arm.seam.detect_fillet) near the seam that the run's own log (run_<stamp>.jsonl,
"detect") put in base_link, placed in the camera by FK. Its two ends, cut to the picture, give 11 keypoints
left to right, all marked visible: the line runs on where the laser's glare hides the corner (the pose model
is to draw the whole seam through it, user request 12/17).

Negatives (an empty label): pictures that look past the work (median depth over 0.6 m), and every picture of
the bags in --neg_bags (12/17 21:08 the robot had been put on a desk: laptop, cables, a game pad).
Pictures where the seam is expected but not found are left out (no label is better than a wrong one).
Every picture also gets an overlay in <out>/check/ for looking at the labels.
Arm-camera pictures can show people: the set stays in data/ (not in git).
"""
import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/rsp_arm"))
from rsp_arm.gap import pose  # noqa: E402
from rsp_arm.kinematics import Arm  # noqa: E402
from rsp_arm.seam import SeamParams, depth_to_points, detect_fillet  # noqa: E402

PULSE = 0.24 * math.pi / 180
NK = 11
URDF = REPO / "src/rsp_description/urdf/rospider_laser_v18.urdf"
ARM = ("joint1", "joint2", "joint3", "joint4", "joint5")


def read_bag(path, every):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image, JointState
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    want = {"/depth_cam/rgb/image_raw": Image, "/depth_cam/depth/image_raw": Image,
            "/controller_manager/joint_states": JointState, "/depth_cam/rgb/camera_info": CameraInfo}
    r.set_filter(rosbag2_py.StorageFilter(topics=list(want)))
    dep = js = K = None
    nxt = 0.0
    while r.has_next():
        topic, data, ts = r.read_next()
        t = ts * 1e-9
        if topic == "/controller_manager/joint_states":
            m = deserialize_message(data, JointState)
            pos = dict(zip(m.name, m.position))
            if all(n in pos for n in ARM):
                js = np.array([pos[n] for n in ARM])
        elif topic == "/depth_cam/depth/image_raw":
            m = deserialize_message(data, Image)
            dep = (t, np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(np.float32) / 1000.0)
        elif topic == "/depth_cam/rgb/camera_info" and K is None:
            K = np.array(deserialize_message(data, CameraInfo).k).reshape(3, 3)
        elif topic == "/depth_cam/rgb/image_raw" and t >= nxt and dep is not None and abs(dep[0] - t) < 0.15:
            m = deserialize_message(data, Image)
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            if m.encoding == "rgb8":
                img = img[..., ::-1]
            nxt = t + every
            yield t, img.copy(), dep[1], js, K


def run_seam(stamp):
    f = REPO / f"data/outputs/weld_real/run_{stamp}.jsonl"
    if not f.exists():
        return None
    for line in f.read_text().splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            if d.get("step") == "detect" and d.get("ok"):
                s = d["seam"]
                return np.array(s["a"]), np.array(s["b"])
    return None


def project(K, p):
    return np.array([K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]])


def keypoints(K, a, b, w, h):
    """11 points from a to b (camera frame), cut to the part in front of the camera and inside the picture."""
    s = np.linspace(0, 1, 400)
    P = a[None] + s[:, None] * (b - a)[None]
    P = P[P[:, 2] > 0.05]
    if len(P) < 2:
        return None
    uv = np.array([project(K, p) for p in P])
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if inside.sum() < 20:
        return None
    P = P[inside]
    t = np.linspace(0, 1, NK)
    pts = np.array([project(K, P[0] + x * (P[-1] - P[0])) for x in t])
    if pts[-1, 0] < pts[0, 0]:                                   # left to right
        pts = pts[::-1]
    return pts


def extend(K, dep, a, b, step=0.002, reach=0.45, tol=0.012, gap=0.08, bad_run=3):
    """Walk the seam line both ways from the found part while the depth at each point still says "corner here".

    Missing depth (the laser's IR hole, glare) is crossed for up to `gap` m, so the line runs on through the laser;
    depth that is clearly nearer (an end plate) or farther (past the plate's edge) for `bad_run` steps ends it.
    Returns the new ends (camera frame), each at the last point the depth confirmed.
    """
    h, w = dep.shape[:2]
    d = (b - a) / np.linalg.norm(b - a)

    def ok(p):
        if p[2] <= 0.05:
            return None
        u, v = project(K, p)
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            return None
        win = dep[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3].astype(float)
        win = win[win > 0]
        if win.size < 5:
            return "gap"
        z = float(np.median(win)) * (1e-3 if dep.dtype == np.uint16 else 1.0)
        return "ok" if abs(z - p[2]) < tol else "bad"

    ends = []
    for start, sgn in ((a, -1), (b, 1)):
        last, miss, bad = start, 0.0, 0
        for k in range(1, int(reach / step)):
            p = start + sgn * k * step * d
            r = ok(p)
            if r is None:
                break
            if r == "ok":
                last, miss, bad = p, 0.0, 0
            elif r == "gap":
                miss += step
                if miss > gap:
                    break
            else:
                bad += 1
                if bad >= bad_run:
                    break
        ends.append(last)
    return ends[0], ends[1]


def jig_grey(img, kp, vmin=115, vmax=200, smax=22, vdiff=30):
    """Both sides of the line are the jig's grey plastic (12/20 hand-moved views: the other inside corners in view
    were a laptop's hinge, black, and the white table; the jig's faces were V 127-175, S < 16)."""
    h, w = img.shape[:2]
    d = kp[-1] - kp[0]
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    vs = []
    for sg in (1, -1):
        px = [hsv[int(v), int(u)] for p in kp for o in range(6, 26, 2)
              for u, v in [p + sg * o * n] if 0 <= u < w and 0 <= v < h]
        if len(px) < 20:
            return False
        px = np.array(px)
        v, sat = float(np.median(px[:, 2])), float(np.median(px[:, 1]))
        if not (vmin <= v <= vmax and sat < smax):
            return False
        vs.append(v)
    return abs(vs[0] - vs[1]) <= vdiff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bags", default="data/outputs/weld_real/bags")
    ap.add_argument("--out", default="data/outputs/weld/realdata")
    ap.add_argument("--every", type=float, default=0.4)
    ap.add_argument("--neg_bags", default="weld_1217_210859")
    ap.add_argument("--val_bags", default="weld_1217_220557")
    a = ap.parse_args()
    out = REPO / a.out
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "check"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cam = Arm(str(URDF), tip="depth_cam_frame")
    neg_bags = set(x for x in a.neg_bags.split(",") if x)
    val_bags = set(x for x in a.val_bags.split(",") if x)
    stats = {}
    bags = glob.glob(os.path.join(str(REPO / a.bags), "weld_*") + "/") + glob.glob(os.path.join(str(REPO / a.bags), "seam_*") + "/")
    for bag in sorted(bags, key=os.path.basename):
        name = os.path.basename(bag.rstrip("/"))
        if not glob.glob(bag + "*.db3") or not os.path.exists(bag + "metadata.yaml"):
            continue
        stamp = name.split("_", 1)[1]
        free = name.startswith("seam_")                              # no run: the jig anywhere, moved by hand
        seam = run_seam(stamp)
        split = "val" if name in val_bags else "train"
        st = stats.setdefault(name, {"pos": 0, "neg": 0, "skip": 0})
        try:
            frames = list(read_bag(bag, a.every))
        except Exception as e:                                       # noqa: BLE001
            print(name, "unreadable:", e)
            continue
        for i, (t, img, dep, js, K) in enumerate(frames):
            h, w = img.shape[:2]
            if K is None:
                K = np.array([[418.26, 0, 326.03], [0, 419.13, 189.92], [0, 0, 1.0]])
            valid = dep[dep > 0]
            far = valid.size == 0 or float(np.median(valid)) > 0.6
            pts = None
            seen = False                                             # does the planned seam fall in the picture?
            if seam is not None and js is not None:
                Ti = np.linalg.inv(pose(cam, js[:4]))
                ea, eb = (Ti[:3, :3] @ seam[0] + Ti[:3, 3]), (Ti[:3, :3] @ seam[1] + Ti[:3, 3])
                seen = keypoints(K, ea - 0.1 * (eb - ea), eb + 0.1 * (eb - ea), w, h) is not None
            if free:                                                 # the biggest inside corner in view
                P = depth_to_points(dep, K, stride=2)
                P = P[P[:, 2] < 0.7]
                m = detect_fillet(P, SeamParams(), view=(0, 0, 0)) if len(P) > 500 else None
                if m is not None and m.length > 0.08:
                    a0, b0 = extend(K, dep, np.asarray(m.a, float), np.asarray(m.b, float))
                    pts = keypoints(K, a0, b0, w, h)
                    if pts is not None and not jig_grey(img, pts):
                        pts = None                                   # a laptop's hinge, the table against a box
            elif name in neg_bags:
                pts = "neg"
            elif far:
                near = float(np.mean((dep > 0) & (dep < 0.6)))      # the jig at the bottom of a far view
                pts = None if (seen and stamp >= "1217_2150") or near > 0.01 else "neg"   # FK only after the j2 refit
            elif seam is not None and js is not None:
                T = pose(cam, js[:4])
                Ti = np.linalg.inv(T)
                ea, eb = (Ti[:3, :3] @ seam[0] + Ti[:3, 3]), (Ti[:3, :3] @ seam[1] + Ti[:3, 3])
                P = depth_to_points(dep, K, stride=2)
                d = (eb - ea) / np.linalg.norm(eb - ea)
                r = P - ea
                al = r @ d
                keep = np.linalg.norm(r - al[:, None] * d, axis=1) < 0.12
                mid = ea + np.clip(-(ea @ d), 0, np.linalg.norm(eb - ea)) * d     # the seam point nearest the camera
                m = detect_fillet(P[keep], SeamParams(), view=(0, 0, 0), expected=(mid, 0.06))
                if m is not None:
                    a0, b0 = extend(K, dep, np.asarray(m.a, float), np.asarray(m.b, float))
                    pts = keypoints(K, a0, b0, w, h)
            if pts is None:
                st["skip"] += 1
                continue
            stem = f"{stamp}_{i:04d}"
            cv2.imwrite(str(out / f"images/{split}/{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            chk = img.copy()
            if isinstance(pts, str):
                (out / f"labels/{split}/{stem}.txt").write_text("")
                st["neg"] += 1
                cv2.putText(chk, "NEG", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                x0, y0 = pts.min(axis=0)
                x1, y1 = pts.max(axis=0)
                pad = 6
                x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w - 1, x1 + pad), min(h - 1, y1 + pad)
                kp = " ".join(f"{u / w:.6f} {v / h:.6f} 2" for u, v in pts)
                (out / f"labels/{split}/{stem}.txt").write_text(
                    f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f} {kp}\n")
                st["pos"] += 1
                for u, v in pts:
                    cv2.circle(chk, (int(round(u)), int(round(v))), 3, (0, 0, 255), -1)
                cv2.polylines(chk, [pts.astype(np.int32)], False, (255, 0, 255), 1)
            cv2.imwrite(str(out / f"check/{stem}.jpg"), chk, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(name, split, st, flush=True)
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nkpt_shape: [11, 3]\n"
                                   f"flip_idx: {list(range(NK - 1, -1, -1))}\nnames:\n  0: seam\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
