"""Seam following on the real robot with the laser's own spot as the check (12/17, docs/design/final-plan.md 8.30).

The first pass on the robot (12/17) put the green spot 4-14 mm beside a seam that the depth camera had found to
0.5 mm: the arm model and the new joint2 servo (7-9 pulses short under load) are off by about a centimetre, all to
one side. So the spot is measured in the colour picture, placed in 3D with the depth picture, and the tool target
is moved across the seam until the spot sits on it: once at the start (aim), then at a few hertz during the pass.

Only the SIDE component is corrected (seam_axes: across the seam, square to the bisector). The beam runs roughly
along the bisector into the corner, so moving the tip along the bisector or along the seam does not move the spot
across it; a spot on one face at distance h from the corner has side component h / sqrt(2) on a square fillet,
which is how far the beam has to move.

The spot is compared with the seam found again in the same depth picture (look), not with the planned seam
through the arm's angles: the camera rides on the same joints as the beam, so a joint error moves both and
only a same-picture comparison sees it.

Pure numpy; the robot side is tools/jetson/weld_follow.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gap import depth_at, seam_axes, seam_gap, triangulate
from .seam import Seam, SeamParams, depth_to_points, detect_fillet

LOOK_PARAMS = SeamParams(n_sample=3000, ransac_iters=120)   # a look runs during the pass: fewer points than at the view


def find_spot(img: np.ndarray, excess: int = 60, min_px: int = 6, r: int = 25):
    """The green laser spot in a colour picture (bgr8 or rgb8: only green against the larger of the other two is
    used, so the order does not matter). Returns (u, v) [px] or None. The spot's centre is saturated (white), so
    the green glow is found first and the brightest pixel near its strongest part is the spot."""
    a = img.astype(np.int16)
    g = a[..., 1] - np.maximum(a[..., 0], a[..., 2])
    m = (g > excess) & (a[..., 1] > 150)
    if int(m.sum()) < min_px:
        return None
    v0, u0 = np.unravel_index(int(np.argmax(np.where(m, g, -999))), g.shape)
    lo_v, lo_u = max(0, v0 - r), max(0, u0 - r)
    win = a[lo_v:v0 + r + 1, lo_u:u0 + r + 1].sum(axis=2)
    near = m[lo_v:v0 + r + 1, lo_u:u0 + r + 1]
    if near.sum() < min_px:
        return None
    peak = win >= win.max() - 15                     # the saturated core (a few pixels)
    vv, uu = np.nonzero(peak)
    return float(lo_u + uu.mean()), float(lo_v + vv.mean())


def find_spots(img: np.ndarray, excess: int = 60, min_px: int = 6, r: int = 12, sep: int = 20, k: int = 4,
               core: int = 650) -> list:
    """Up to k laser spots, strongest first (12/17 evening: the grey panels are glossy, so the beam's spot on one
    face often shows a second spot, its reflection, on the other). Each is the bright core of a green blob; blobs
    closer than `sep` px to a stronger one are taken as the same spot."""
    a = img.astype(np.int16)
    g = a[..., 1] - np.maximum(a[..., 0], a[..., 2])
    m = (g > excess) & (a[..., 1] > 150)
    score = np.where(m, g, -999).astype(np.int32)
    tot = a.sum(axis=2)
    out = []
    for _ in range(k):
        if int((score > -999).sum()) < min_px:
            break
        v0, u0 = np.unravel_index(int(np.argmax(score)), score.shape)
        lo_v, lo_u = max(0, v0 - r), max(0, u0 - r)
        near = m[lo_v:v0 + r + 1, lo_u:u0 + r + 1]
        win = tot[lo_v:v0 + r + 1, lo_u:u0 + r + 1]
        if near.sum() >= min_px and win.max() >= core:            # a saturated core: a spot, not the glow
            vv, uu = np.nonzero(win >= win.max() - 15)
            out.append((float(lo_u + uu.mean()), float(lo_v + vv.mean())))
        yy, xx = np.ogrid[:score.shape[0], :score.shape[1]]
        score[(yy - v0) ** 2 + (xx - u0) ** 2 <= sep ** 2] = -999
    return out


def ring_depth(depth_m: np.ndarray, uv, r0: int = 8, r1: int = 18) -> float:
    """Median depth in a ring around uv: the depth picture has a hole at a bright spot (12/17 evening: the green
    laser leaks infrared, which blinds the depth camera right there)."""
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    lo_v, lo_u = max(0, v0 - r1), max(0, u0 - r1)
    z = depth_m[lo_v:v0 + r1 + 1, lo_u:u0 + r1 + 1]
    yy, xx = np.mgrid[lo_v:lo_v + z.shape[0], lo_u:lo_u + z.shape[1]]
    d2 = (yy - v0) ** 2 + (xx - u0) ** 2
    z = z[(d2 >= r0 ** 2) & (d2 <= r1 ** 2) & np.isfinite(z) & (z > 0)]
    return float(np.median(z)) if z.size >= 10 else float("nan")


def pick_spot(cands, depth_m, K, beam, beam_tol: float = 0.008, depth_tol: float = 0.012, r: int = 4):
    """Of several spot candidates, the one that is the beam's own spot: on the beam line (the pixel's ray passes
    within beam_tol of it) AND where the depth picture has a surface at the point found on the beam (within
    depth_tol). A reflection on the other face sits on the beam's picture line too (the beam is seen nearly end
    on) but there is no surface at the beam point it gives. Returns (uv, info) or (None, info)."""
    K3 = _k(K)
    rows = []
    for uv in cands:
        p, t, miss = triangulate(K3, uv, beam[0], beam[1])
        z = ring_depth(depth_m, uv)
        gap = (z - p[2]) if np.isfinite(z) and z > 0 else None
        rows.append({"uv": uv, "t_mm": t * 1000, "miss_mm": miss * 1000, "depth_gap_mm": None if gap is None else gap * 1000})
    ok = [x for x in rows if x["miss_mm"] <= beam_tol * 1000 and x["depth_gap_mm"] is not None
          and abs(x["depth_gap_mm"]) <= depth_tol * 1000]
    info = {"cands": [[round(x["uv"][0], 1), round(x["uv"][1], 1), round(x["t_mm"]), None if x["depth_gap_mm"] is None
                       else round(x["depth_gap_mm"], 1), round(x["miss_mm"], 1)] for x in rows]}   # u, v, t, depth gap, miss
    if not ok:
        return None, info
    best = min(ok, key=lambda x: abs(x["depth_gap_mm"]))
    return best["uv"], info


def spot_point(uv, depth_m: np.ndarray, K, T_base_cam: np.ndarray, r: int = 10) -> np.ndarray | None:
    """The spot in base_link: the pixel's ray (colour intrinsics K) at the depth picture's median depth around it.
    T_base_cam: 4x4 of the optical frame (x right, y down, z forward). None without a depth value there."""
    z = depth_at(depth_m, uv, r)
    if not np.isfinite(z) or z <= 0:
        return None
    K = np.asarray(K, float)
    fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if K.ndim == 2 else K
    p = np.array([(uv[0] - cx) * z / fx, (uv[1] - cy) * z / fy, z])
    return T_base_cam[:3, :3] @ p + T_base_cam[:3, 3]


def _k(K):
    K = np.asarray(K, float)
    if K.ndim == 2:
        return K
    fx, fy, cx, cy = K
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def look(seam: Seam, uv, depth_m: np.ndarray, K, T_base_cam: np.ndarray, beam=None, beam_tol: float = 0.008,
         radius: float = 0.03, crop: float = 0.06, params: SeamParams | None = None, r: int = 10):
    """One look with the seam and the spot measured in the SAME depth picture, in the camera's frame.

    Why (12/17): the camera (link4) and the beam (link5) hang on the same joints 1-4. Placed in base_link through
    the commanded angles, the spot looked about 1 cm from the planned seam at the start of the first pass; the same
    picture shows it on the wall at least 3.5 cm above the corner (the wall runs on below it to the picture's
    edge). Measured in one picture, the spot-to-seam offset does not depend on the arm's angles. The depth picture
    is registered to the colour one (align_mode, docs/experiments/2026-11-17-robot-readonly-measurement.md), so
    one K serves both; an error in K moves the spot and the seam together and drops out.

    seam: the planned seam in base_link. T_base_cam: the camera pose from FK, used only to know where to look and
    which face is which. beam = (point, unit direction) of the real beam in the camera frame (calibrated): a spot
    farther than beam_tol from it is something else (12/17: a reflection 46 mm off the beam was taken for the spot);
    with a beam the spot is placed on it (triangulate), so info["t_mm"] is how far past the exit the beam hit.

    Returns (spot, info). spot: a base_link point with the measured (along, side, out) offsets laid on the PLANNED
    seam's axes, ready for DotCorrector.update; None otherwise, with info["how"]:
      "no_spot" / "no_depth" / "off_beam"  nothing usable;
      "seek"   the seam is not in the picture but the spot is on one face: info["seek"] = +1/-1 is the sign of its
               side offset (DotCorrector.seek moves toward the corner);
      "no_seam" neither.
    """
    if uv is None or (isinstance(uv, list) and not uv):
        return None, {"how": "no_spot"}
    K3 = _k(K)
    info: dict = {}
    if isinstance(uv, list):                                    # several candidates (find_spots): the beam's own
        if beam is None:
            uv = uv[0]
        else:
            uv, pinfo = pick_spot(uv, depth_m, K3, beam, beam_tol)
            info.update(pinfo)
            if uv is None:
                return None, {**info, "how": "no_pick"}
        info["uv"] = uv
    z = depth_at(depth_m, uv, r)
    if beam is not None:
        # The spot where the pixel's ray meets the beam, not the depth there (12/17 evening: next to a corner and
        # closer than the camera's 0.18 m the depth picture reads another surface; the pixel was on the beam
        # within 2-8 mm while the depth said 12-21 mm off). The depth is kept as a check.
        p_cam, t, miss = triangulate(K3, uv, beam[0], beam[1])
        info.update(t_mm=t * 1000, miss_mm=miss * 1000,
                    depth_gap_mm=(z - p_cam[2]) * 1000 if np.isfinite(z) and z > 0 else None)
        if miss > beam_tol:
            return None, {**info, "how": "off_beam"}
    else:
        if not np.isfinite(z) or z <= 0:
            return None, {"how": "no_depth"}
        p_cam = np.array([(uv[0] - K3[0, 2]) * z / K3[0, 0], (uv[1] - K3[1, 2]) * z / K3[1, 1], z])
    exp = seam.moved(np.linalg.inv(T_base_cam))                 # the planned seam where FK says the camera sees it
    P = depth_to_points(depth_m, K3, stride=2)
    d = exp.direction / np.linalg.norm(exp.direction)
    rr = P - exp.a
    al = rr @ d
    keep = (al > -0.02) & (al < exp.length + 0.02) & (np.linalg.norm(rr - al[:, None] * d, axis=1) < crop)
    why: list = []
    m = detect_fillet(P[keep], params or LOOK_PARAMS, view=(0.0, 0.0, 0.0), why=why,
                      expected=(0.5 * (exp.a + exp.b), radius))
    if m is None:
        face = spot_face(depth_m, K3, uv, exp)
        if face is None:
            return None, {**info, "how": "no_seam", "why": why[-1] if why else None}
        u = np.cross(d, exp.normals[face])                      # on that face, square to the seam
        u = u if u @ exp.bisector > 0 else -u                   # away from the corner
        return None, {**info, "how": "seek", "face": face, "seek": float(np.sign(u @ seam_axes(exp)[1])),
                      "why": why[-1] if why else None}
    if m.direction @ exp.direction < 0:                         # same travel direction as the plan: same side sign
        m = Seam(m.b, m.a, -m.direction, m.normals, m.bisector, m.angle_deg, m.rms, m.n_support, dict(m.info))
    g = seam_gap(m, p_cam)
    along = seam_gap(exp, p_cam).along
    ds, ss, bs = seam_axes(seam)
    spot = seam.a + along * ds + g.side * ss + g.standoff * bs
    dm = m.direction / np.linalg.norm(m.direction)
    foot = m.a + ((p_cam - m.a) @ dm) * dm                      # the measured seam next to the spot
    sh = seam_gap(exp, foot)                                    # where it is against where FK put it: the arm's error
    return spot, {**info, "how": "camera", "seam_shift_side_mm": sh.side * 1000,
                  "seam_shift_out_mm": sh.standoff * 1000, "seam_rms_mm": m.rms * 1000}


def beam_gap(seam: Seam, depth_m: np.ndarray, K, T_base_cam: np.ndarray, beam, dist: float,
             radius: float = 0.04, crop: float = 0.07, params: SeamParams | None = None):
    """Where the beam passes the seam, from geometry alone: the seam found in this depth picture against the
    calibrated beam line, both in the camera frame. No laser spot is needed (12/17 evening: on the glossy panels
    the spot and its reflection sit on both faces next to the corner, and which one is picked flips the side
    error by about 1 cm). Its accuracy is that of the beam calibration (spots 0.3-4 mm off the line that evening).

    Returns (spot, info) like look(): spot is the beam's closest point to the seam with its (along, side, out)
    laid on the PLANNED seam's axes; None with info["how"] = "no_seam" if no seam is found near the beam."""
    K3 = _k(K)
    o, d = np.asarray(beam[0], float), np.asarray(beam[1], float) / np.linalg.norm(beam[1])
    exp = seam.moved(np.linalg.inv(T_base_cam))
    P = depth_to_points(depth_m, K3, stride=2)
    c = o + dist * d                                            # where the beam's working point is
    de = exp.direction / np.linalg.norm(exp.direction)
    c2 = exp.a + ((c - exp.a) @ de) * de                        # the planned seam next to it
    m, why = None, []
    for centre in (c, c2):
        keep = np.linalg.norm(P - centre, axis=1) < crop
        m = detect_fillet(P[keep], params or LOOK_PARAMS, view=(0.0, 0.0, 0.0), why=why, expected=(centre, radius))
        if m is not None:
            break
    if m is None:
        return None, {"how": "no_seam", "why": why[-1] if why else None}
    return beam_vs_seam(seam, m, exp, o, d, "beam")


def beam_vs_seam(seam: Seam, m: Seam, exp: Seam, o, d, how: str):
    """The beam (o, unit d) against a seam m found in the picture, both in the camera frame; exp is the planned
    seam in the camera frame. The spot-equivalent as beam_gap returns it."""
    if m.direction @ exp.direction < 0:
        m = Seam(m.b, m.a, -m.direction, m.normals, m.bisector, m.angle_deg, m.rms, m.n_support, dict(m.info))
    dm = m.direction / np.linalg.norm(m.direction)
    w = o - m.a
    b_, den = d @ dm, 1.0 - (d @ dm) ** 2
    t = (b_ * (dm @ w) - (d @ w)) / max(den, 1e-9)              # closest point of the beam to the seam line
    pb = o + t * d
    g = seam_gap(m, pb)
    along = seam_gap(exp, pb).along
    ds, ss, bs = seam_axes(seam)
    spot = seam.a + along * ds + g.side * ss + g.standoff * bs
    foot = m.a + ((pb - m.a) @ dm) * dm
    sh = seam_gap(exp, foot)
    return spot, {"how": how, "t_mm": t * 1000, "seam_shift_side_mm": sh.side * 1000,
                  "seam_shift_out_mm": sh.standoff * 1000, "seam_rms_mm": m.rms * 1000}


def yolo_gap(seam: Seam, kp, kconf, depth_m: np.ndarray, K, T_base_cam: np.ndarray, beam, min_kconf: float = 0.3,
             lift: str = "plan"):
    """beam_gap with the seam taken from the colour picture: the YOLO pose keypoints along the corner, lifted to 3D.
    lift "plan" (12/20 default, user: "depth는 초기 계획기로만 두고 yolo로 보정"): the keypoint rays meet the
    planned seam's floor face (seam_yolo.seam_from_plan), no depth needed, so the camera may be closer than the
    depth camera's ~28 cm; the depth faces are the fallback. "depth": the depth faces first
    (seam_yolo.seam_from_keypoints, which also checks it is an inside corner), the plan as the fallback.
    The keypoints run on through the laser's glare (the model was taught the whole corner there). None with
    info["how"] = "no_yolo" if neither gives a line."""
    from .seam_yolo import seam_from_keypoints, seam_from_plan
    o, d = np.asarray(beam[0], float), np.asarray(beam[1], float) / np.linalg.norm(beam[1])
    why = []
    kp = np.asarray(kp, float)

    def by_plan():
        return seam_from_plan(kp, seam, _k(K), T_base_cam, why=why, kconf=kconf, min_kconf=min_kconf)

    def by_depth():
        if depth_m is None:
            why.append("no depth picture")
            return None
        return seam_from_keypoints(kp, depth_m, _k(K), T_base_cam, why=why, kconf=kconf, min_kconf=min_kconf)

    first, second = (by_plan, by_depth) if lift == "plan" else (by_depth, by_plan)
    mb = first() or second()
    if mb is None:
        return None, {"how": "no_yolo", "why": why[-1] if why else None}
    Ti = np.linalg.inv(T_base_cam)
    sp, info = beam_vs_seam(seam, mb.moved(Ti), seam.moved(Ti), o, d, "yolo")
    return sp, {**info, "line_from": mb.info.get("source")}


def spot_face(depth_m: np.ndarray, K, uv, seam_cam: Seam, r: int = 15, min_cos: float = 0.85):
    """Which face of the seam (index into seam_cam.normals, camera frame) the surface around pixel uv is, from the
    normal of a plane through the depth there; None if it matches neither (an edge, the background, too few
    points). FK only has to be right to some 30 degrees for this."""
    K3 = _k(K)
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    lo_v, lo_u = max(0, v0 - r), max(0, u0 - r)
    z = depth_m[lo_v:v0 + r + 1, lo_u:u0 + r + 1]
    vv, uu = np.mgrid[lo_v:lo_v + z.shape[0], lo_u:lo_u + z.shape[1]]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 30:
        return None
    P = np.stack([(uu[ok] - K3[0, 2]) * z[ok] / K3[0, 0], (vv[ok] - K3[1, 2]) * z[ok] / K3[1, 1], z[ok]], 1)
    c = P.mean(axis=0)
    _, sv, Vt = np.linalg.svd(P - c, full_matrices=False)
    if sv[2] > 0.3 * sv[1]:                                     # not one plane
        return None
    n = Vt[2]
    cos = [abs(float(n @ (m / np.linalg.norm(m)))) for m in seam_cam.normals]
    k = int(np.argmax(cos))
    return k if cos[k] >= min_cos else None


@dataclass
class DotCorrector:
    """Correction of the tool target across the seam [m, base_link], from spot measurements.
    gain: share of the measured side error taken per look; step: most it moves per look; limit: most in all;
    gate: a spot farther than this from the seam line is not used (12/17: late in the first pass the beam went past
    the jig and hit things behind it; look() also drops spots off the beam line). limit: 12/17 the start was off by
    3.5 cm or more along the wall. `lost` counts looks in a row without a usable spot."""
    seam: Seam
    gain: float = 0.7
    step: float = 0.004
    limit: float = 0.060
    gate: float = 0.080
    seek_step: float = 0.008
    lost: int = 0
    side: float = 0.0                                # accumulated correction along seam_axes' side [m]
    log: list = field(default_factory=list)

    @property
    def offset(self) -> np.ndarray:
        return self.side * seam_axes(self.seam)[1]

    def update(self, spot) -> dict:
        """One look: spot = base_link point of the spot (or None). Returns what was measured and done."""
        g = seam_gap(self.seam, spot) if spot is not None else None
        if g is None or g.dist > self.gate:
            self.lost += 1
            rec = {"seen": False, "side_mm": None, "corr_mm": self.side * 1000, "lost": self.lost,
                   "far_mm": None if g is None else g.dist * 1000}
        else:
            self.lost = 0
            d = float(np.clip(-self.gain * g.side, -self.step, self.step))
            self.side = float(np.clip(self.side + d, -self.limit, self.limit))
            rec = {"seen": True, "along_mm": g.along * 1000, "side_mm": g.side * 1000, "out_mm": g.standoff * 1000,
                   "corr_mm": self.side * 1000}
        self.log.append(rec)
        return rec

    def seek(self, sign: float) -> dict:
        """One look that found the spot on one face but not the seam (dot_follow.look "seek"): move toward the
        corner by seek_step. Counts as seen for `lost` (the spot is on the work)."""
        self.lost = 0
        self.side = float(np.clip(self.side - float(sign) * self.seek_step, -self.limit, self.limit))
        rec = {"seen": False, "seek": float(sign), "side_mm": None, "corr_mm": self.side * 1000}
        self.log.append(rec)
        return rec


def trim(seam: Seam, max_len: float, center=None) -> Seam:
    """The seam cut to at most max_len [m], kept around `center` (a base_link point; default its middle)."""
    if seam.length <= max_len:
        return seam
    d = seam.direction / np.linalg.norm(seam.direction)
    s0 = 0.5 * seam.length if center is None else float(np.clip((np.asarray(center) - seam.a) @ d, 0, seam.length))
    s0 = float(np.clip(s0, max_len / 2, seam.length - max_len / 2))
    a, b = seam.a + (s0 - max_len / 2) * d, seam.a + (s0 + max_len / 2) * d
    return Seam(a, b, d, seam.normals, seam.bisector, seam.angle_deg, seam.rms, seam.n_support, dict(seam.info))


def seam_to_dict(s: Seam) -> dict:
    return {"a": s.a.tolist(), "b": s.b.tolist(), "direction": s.direction.tolist(), "normals": [np.asarray(n).tolist() for n in s.normals],
            "bisector": s.bisector.tolist(), "angle_deg": float(s.angle_deg), "rms": float(s.rms), "n_support": int(s.n_support)}


def seam_from_dict(d: dict) -> Seam:
    return Seam(np.array(d["a"]), np.array(d["b"]), np.array(d["direction"]), tuple(np.array(n) for n in d["normals"]),
                np.array(d["bisector"]), d["angle_deg"], d["rms"], d["n_support"])
