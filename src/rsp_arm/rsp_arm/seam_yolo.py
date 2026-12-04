"""The fillet seam from the colour picture (YOLO pose keypoints) and the depth picture together
(docs/design/site-plan.md S5). numpy, plus onnxruntime for the model.

The keypoint model (rl/scripts/weld_seam_train.py, exported to ONNX) gives NK points along the
seam, left to right, in the colour picture. Here they become a seam in 3D:
  1. the points' depths (median of a small window; the inside corner has a depth, it is not an
     edge against the background) -> 3D points -> a 3D line (least squares); the ends are the
     outer keypoints projected on that line
  2. the two faces: depth points in two bands beside the line in the picture (one on each side),
     a plane through each -> the faces' normals (toward the camera) and the bisector
This needs the colour and depth pictures to be one camera (the simulator) or registered to each
other (the robot's depth camera: depth-to-colour registration on; not checked yet).

Unlike sim_weld.py's "yolo" (rays cut with the KNOWN seam height, plate assumed level) nothing
about the work is assumed here except that it is two flat faces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .seam import Seam
from .seam_image import fit_line


@dataclass
class Keypoints:
    xy: np.ndarray        # NK x 2 [px] in the picture
    conf: float           # the box's score
    kconf: np.ndarray     # NK keypoint scores


class SeamYolo:
    """A YOLO pose model (one class) exported to ONNX (ultralytics `export(format="onnx")`)."""

    def __init__(self, path: str, conf: float = 0.5, imgsz: int = 640):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                                                          if p in ort.get_available_providers()])
        self.inp = self.sess.get_inputs()[0].name
        self.conf, self.imgsz = conf, imgsz

    def __call__(self, bgr: np.ndarray) -> Keypoints | None:
        h, w = bgr.shape[:2]
        s = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        import cv2
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        px, py = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2       # ultralytics' letterbox: centred, grey 114
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = img
        x = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0]   # (4 + 1 + 3 NK, anchors)
        score = out[4]
        i = int(np.argmax(score))
        if score[i] < self.conf:
            return None
        k = out[5:, i].reshape(-1, 3)
        xy = np.stack([(k[:, 0] - px) / s, (k[:, 1] - py) / s], 1)
        return Keypoints(xy, float(score[i]), k[:, 2])


def _depth_at(D, u, v, r=2):
    h, w = D.shape
    u0, v0 = int(round(u)), int(round(v))
    win = D[max(0, v0 - r):min(h, v0 + r + 1), max(0, u0 - r):min(w, u0 + r + 1)]
    win = win[np.isfinite(win) & (win > 0)]
    return float(np.median(win)) if win.size else math.nan


def _plane(P):
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    rms = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
    return c, n, rms


def seam_from_keypoints(kp: np.ndarray, D: np.ndarray, K, T_base_cam: np.ndarray, band=(6, 40),
                        stride: int = 2, why: list | None = None, kconf: np.ndarray | None = None,
                        min_kconf: float = 0.5) -> Seam | None:
    """kp: NK x 2 [px]; D: depth [m] of the SAME picture; K: fx, fy, cx, cy (or 3 x 3); T_base_cam:
    the camera (optical) in base_link. Returns the seam in base_link, or None (reason in `why`).
    Only an INSIDE corner is accepted (each face's middle in front of the other face's plane), as
    seam.detect_fillet: a box's or an offcut's outer edge is two planes at 90 deg too."""
    why = [] if why is None else why
    if np.ndim(K) == 2:
        K = (K[0][0], K[1][1], K[0][2], K[1][2])
    fx, fy, cx, cy = (float(v) for v in K)

    def back(u, v, z):
        return np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])

    kp = np.asarray(kp, float)
    if kconf is not None:
        kp = kp[np.asarray(kconf) >= min_kconf]
    pts = []
    for u, v in kp:
        z = _depth_at(D, u, v)
        if math.isfinite(z):
            pts.append(back(u, v, z))
    if len(pts) < max(4, len(kp) // 2):
        why.append(f"depth at only {len(pts)} of {len(kp)} keypoints")
        return None
    P = np.array(pts)
    c = P.mean(0)
    d = np.linalg.svd(P - c, full_matrices=False)[2][0]
    off = np.linalg.norm((P - c) - np.outer((P - c) @ d, d), axis=1)
    for _ in range(2):                              # one bad depth (an end on the background) must not tilt the line
        keep = off < max(0.002, 3.0 * np.median(off))
        if keep.sum() < 4 or keep.all():
            break
        P = P[keep]
        c = P.mean(0)
        d = np.linalg.svd(P - c, full_matrices=False)[2][0]
        off = np.linalg.norm((P - c) - np.outer((P - c) @ d, d), axis=1)
    if np.median(off) > 0.004:
        why.append(f"keypoints not on one 3D line (median {1000 * np.median(off):.1f} mm)")
        return None

    # the two faces: bands of pixels on either side of the line in the picture
    p0, n2 = fit_line(kp)
    t2 = np.array([n2[1], -n2[0]])
    s_kp = (kp - p0) @ t2
    lo, hi = float(s_kp.min()), float(s_kp.max())
    h, w = D.shape
    sides = []
    for sign in (+1, -1):
        Q = []
        for s_ in np.arange(lo, hi, stride * 2):
            for o in np.arange(band[0], band[1], stride):
                u, v = p0 + s_ * t2 + sign * o * n2
                if 0 <= u < w and 0 <= v < h:
                    z = D[int(v), int(u)]
                    if np.isfinite(z) and z > 0:
                        Q.append(back(u, v, float(z)))
        if len(Q) < 30:
            why.append(f"too few depth points beside the seam ({len(Q)})")
            return None
        Q = np.array(Q)
        cq, nq, rms = _plane(Q)
        for _ in range(2):                          # drop what is not on the face (other parts, the edge)
            keep = np.abs((Q - cq) @ nq) < max(0.002, 2.5 * rms)
            if keep.sum() < 30:
                break
            cq, nq, rms = _plane(Q[keep])
        if nq @ cq > 0:                             # toward the camera (the camera is at the origin)
            nq = -nq
        sides.append((nq, rms, cq))
    (na, ra, ca), (nb, rb, cb) = sides
    if (ca - cb) @ nb <= 0.0 or (cb - ca) @ na <= 0.0:
        why.append("an outside edge, not an inside corner")
        return None
    ang = math.degrees(math.acos(np.clip(na @ nb, -1.0, 1.0)))      # between the normals; opening = 180 - this
    if ang < 40.0 or ang > 140.0:
        why.append(f"the faces beside the line meet at {180 - ang:.0f} deg")
        return None
    R, tc = T_base_cam[:3, :3], T_base_cam[:3, 3]
    ends = [c + ((P[0] - c) @ d) * d, c + ((P[-1] - c) @ d) * d]
    a, b = (R @ e + tc for e in ends)
    na_b, nb_b = R @ na, R @ nb
    bis = na_b + nb_b
    bis /= np.linalg.norm(bis)
    direction = (b - a) / np.linalg.norm(b - a)
    return Seam(a, b, direction, (na_b, nb_b), bis, 180.0 - ang, max(ra, rb), len(P),
                info={"source": "yolo+depth", "line_mm": float(1000 * np.median(off))})
