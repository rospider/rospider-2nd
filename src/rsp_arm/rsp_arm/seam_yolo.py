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

    def __init__(self, path: str, conf: float = 0.5, imgsz: int = 640, trt_cache: str | None = None):
        """trt_cache: a folder for TensorRT engines; when set and onnxruntime has TensorRT (the Jetson host's
        onnxruntime 1.22 does, our container's CPU build does not), the model runs in TensorRT FP16. The first
        start builds the engine (minutes); later starts load it from that folder."""
        import onnxruntime as ort
        avail = ort.get_available_providers()
        prov: list = []
        if trt_cache and "TensorrtExecutionProvider" in avail:
            prov.append(("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                                       "trt_engine_cache_path": trt_cache}))
        prov += [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.sess = ort.InferenceSession(path, providers=prov)
        self.provider = self.sess.get_providers()[0]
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


@dataclass
class SeamEnds:
    """The seam's two ends in the picture. Start = the LEFT end, end = the RIGHT end (user, 2026-12-20).
    The labels are the part of the seam inside the picture (rl/scripts/weld_jig_data.py clip_segment), so an
    outer keypoint is either the seam's real end or where the picture cuts it: `*_cut` marks an end whose line,
    carried on outward, reaches the picture's border within `edge` px (the seam may go on outside). The model
    stops 50-70 px short of the border there (12/20 arm scan), hence the wide default. Not cut = a real end as
    far as the picture goes (not checked against depth)."""
    xy: np.ndarray        # NK x 2, start to end
    kconf: np.ndarray     # NK, the same order
    start: np.ndarray     # [u, v]
    end: np.ndarray
    start_cut: bool
    end_cut: bool


def _to_border(p: np.ndarray, d: np.ndarray, w: int, h: int) -> float:
    """distance from p along the unit direction d to the picture's border [px] (0 if p is outside)."""
    if p[0] < 0 or p[1] < 0 or p[0] > w - 1 or p[1] > h - 1:
        return 0.0
    t = math.inf
    for c, dc, hi in ((p[0], d[0], w - 1), (p[1], d[1], h - 1)):
        if dc > 1e-9:
            t = min(t, (hi - c) / dc)
        elif dc < -1e-9:
            t = min(t, -c / dc)
    return t


def seam_ends(kp: Keypoints, w: int, h: int, edge: float = 60.0) -> SeamEnds:
    """Order the keypoints left to right (the model is trained that way; flipped output is put back) and mark
    each end as cut by the picture's border or not (the line carried on outward, see SeamEnds)."""
    xy, kc = np.asarray(kp.xy, float), np.asarray(kp.kconf, float)
    if xy[0, 0] > xy[-1, 0]:
        xy, kc = xy[::-1].copy(), kc[::-1].copy()
    d = xy[-1] - xy[0]
    d = d / max(float(np.linalg.norm(d)), 1e-9)                     # start -> end
    start_cut = _to_border(xy[0], -d, w, h) < edge
    end_cut = _to_border(xy[-1], d, w, h) < edge
    return SeamEnds(xy, kc, xy[0].copy(), xy[-1].copy(), bool(start_cut), bool(end_cut))


def draw_seam(img: np.ndarray, kp: Keypoints | None, txt: str = "", edge: float = 60.0) -> SeamEnds | None:
    """Draw the seam on `img` (BGR, in place): the line, the keypoints (red: score >= 0.5, orange: lower), the
    start S (green) and the end E (blue); a cut end is a hollow grey ring with "S cut" / "E cut". `txt` goes
    top left, after the seam's score. Returns the ends (None without a seam)."""
    import cv2
    h, w = img.shape[:2]
    e = seam_ends(kp, w, h, edge) if kp is not None else None
    if e is not None:
        pts = e.xy.astype(np.int32)
        cv2.polylines(img, [pts], False, (255, 0, 255), 2)
        for (u, v), c in zip(pts, e.kconf):
            cv2.circle(img, (int(u), int(v)), 4, (0, 0, 255) if c >= 0.5 else (0, 200, 255), -1)
        for name, p, is_cut, col in (("S", e.start, e.start_cut, (0, 200, 0)), ("E", e.end, e.end_cut, (255, 120, 0))):
            q = (int(round(p[0])), int(round(p[1])))
            if is_cut:
                cv2.circle(img, q, 9, (160, 160, 160), 2)
                label = f"{name} cut"
            else:
                cv2.circle(img, q, 9, col, -1)
                label = name
            org = (min(max(q[0] - 12, 2), w - 70), max(q[1] - 14, 14))
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255) if is_cut else col, 1)
        head = f"seam {kp.conf:.2f}  S {'cut' if e.start_cut else 'end'}  E {'cut' if e.end_cut else 'end'}"
    else:
        head = "no seam"
    head = f"{head}  {txt}".strip()
    cv2.putText(img, head, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(img, head, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return e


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


def _depth_line(P: np.ndarray, n_kp: int, why: list):
    """The keypoints' 3D points (from their own depth) on one line, or None (reason in why)."""
    if len(P) < max(4, n_kp // 2):
        why.append(f"depth at only {len(P)} of {n_kp} keypoints")
        return None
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
    return P


def _faces_line(kp, na, ca, nb, cb, K, why: list, max_px: float = 4.0):
    """The ends of the faces' corner line under the first and last keypoint (camera frame), or None if the
    keypoints are more than max_px (median) off that line in the picture."""
    fx, fy, cx, cy = K
    d = np.cross(na, nb)
    d /= np.linalg.norm(d)
    c = np.linalg.solve(np.stack([na, nb, d]), np.array([na @ ca, nb @ cb, d @ (0.5 * (ca + cb))]))
    on, px = [], []
    for u, v in kp:
        r = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        r /= np.linalg.norm(r)
        b_ = r @ d
        den = max(1.0 - b_ ** 2, 1e-9)
        q = c + ((b_ * (r @ c) - d @ c) / den) * d          # the line's point closest to the ray
        on.append(q)
        px.append(math.hypot(fx * (q[0] / q[2] - r[0] / r[2]), fy * (q[1] / q[2] - r[1] / r[2])))
    if np.median(px) > max_px:
        why.append(f"keypoints {np.median(px):.1f} px off the faces' corner")
        return None
    on = np.array(on)
    al = (on - c) @ d
    return [on[int(np.argmin(al))], on[int(np.argmax(al))]]


def seam_from_plan(kp: np.ndarray, plan: Seam, K, T_base_cam: np.ndarray, why: list | None = None,
                   kconf: np.ndarray | None = None, min_kconf: float = 0.5, min_cos: float = 0.2,
                   ends: float | None = 0.003) -> Seam | None:
    """The seam from the YOLO keypoints WITHOUT depth (12/20, user: "depth는 초기 계획기로만 두고 yolo로 보정",
    "depth가 죽더라도 가깝게"): each keypoint's ray meets the planned seam's floor face (the face whose normal is
    the most vertical in base_link, through the planned line). A jig that moved on the floor keeps that plane, so
    the line found there follows a shift or turn of the jig; only an error in the planned floor height leaks in
    (about 1:1 at a 45 deg view). plan: the seam in base_link (tags or the first depth look). Returns the seam in
    base_link (normals and opening from the plan), or None (reason in `why`).
    ends: keypoints farther than this past the planned seam's ends are dropped (12/20 run 11: at the plate's left
    end the model still gives all 11 keypoints, 5 of them past the plate on the floor; the line through them was
    10~12 mm off for the first 3~4 cm). None keeps them all."""
    why = [] if why is None else why
    if np.ndim(K) == 2:
        K = (K[0][0], K[1][1], K[0][2], K[1][2])
    fx, fy, cx, cy = (float(v) for v in K)
    kp = np.asarray(kp, float)
    if kconf is not None:
        kp = kp[np.asarray(kconf) >= min_kconf]
    if len(kp) < 4:
        why.append(f"only {len(kp)} keypoints")
        return None
    k = int(np.argmax([abs(float(n[2])) for n in plan.normals]))
    n = np.asarray(plan.normals[k], float)
    p0 = np.asarray(plan.a, float)
    R, tc = T_base_cam[:3, :3], T_base_cam[:3, 3]
    P = []
    for u, v in kp:
        d = R @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        d /= np.linalg.norm(d)
        den = float(n @ d)
        if abs(den) < min_cos:
            continue
        t = float(n @ (p0 - tc)) / den
        if t > 0.0:
            P.append(tc + t * d)
    if len(P) < 4:
        why.append(f"only {len(P)} keypoint rays meet the planned floor face")
        return None
    P = np.array(P)
    if ends is not None:
        al0 = (P - p0) @ np.asarray(plan.direction, float)
        P = P[(al0 >= -ends) & (al0 <= plan.length + ends)]
        if len(P) < 4:
            why.append(f"only {len(P)} keypoints on the plate (the rest past its ends)")
            return None
    c = P.mean(0)
    dl = np.linalg.svd(P - c, full_matrices=False)[2][0]
    if dl @ plan.direction < 0:
        dl = -dl
    al = (P - c) @ dl
    a, b = c + al.min() * dl, c + al.max() * dl
    rms = float(np.sqrt(np.mean(np.sum(((P - c) - np.outer(al, dl)) ** 2, axis=1))))
    return Seam(a, b, dl, tuple(plan.normals), plan.bisector, plan.angle_deg, rms, len(P),
                info={"source": "yolo+plan"})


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
    if len(kp) < 4:
        why.append(f"only {len(kp)} keypoints")
        return None
    P = _depth_line(np.array(pts), len(kp), why)    # the keypoints' own depth: the fallback below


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
    # The line: where the two faces meet, if the keypoints lie on it in the picture (12/17 real pictures: the
    # depth right on the corner is often missing or jumps to one face, and the laser's IR leaves a hole there);
    # else the keypoints' own depth (the jig's wall and floor are two panels each, a little off one plane, and
    # where a face's band spans both the planes' corner can be 5-12 px off the picture's corner).
    ends, src = _faces_line(kp, na, ca, nb, cb, (fx, fy, cx, cy), why), "yolo+faces"
    if ends is None:
        if P is None:
            return None
        c = P.mean(0)
        d = np.linalg.svd(P - c, full_matrices=False)[2][0]
        ends, src = [c + ((P[0] - c) @ d) * d, c + ((P[-1] - c) @ d) * d], "yolo+depth"
    R, tc = T_base_cam[:3, :3], T_base_cam[:3, 3]
    a, b = (R @ e + tc for e in ends)
    na_b, nb_b = R @ na, R @ nb
    bis = na_b + nb_b
    bis /= np.linalg.norm(bis)
    direction = (b - a) / np.linalg.norm(b - a)
    return Seam(a, b, direction, (na_b, nb_b), bis, 180.0 - ang, max(ra, rb), len(kp), info={"source": src})
