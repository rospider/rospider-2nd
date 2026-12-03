"""Fillet seam from depth points: the line where two flat faces meet (numpy only).

A fillet joint is a plate standing on (or against) another one. The seam is the inside corner,
so it is found as the intersection of the two faces, each fitted as a plane to points that lie
AWAY from the corner: right at the fold a depth camera rounds the corner off.

  points (any one frame, metres)
    -> up to `max_planes` planes, one after the other (RANSAC, then a least-squares refit)
    -> the pair that meets at a fillet angle and has points of BOTH faces next to its line
       (a floor under the plate is parallel to the plate's top and also meets the wall, but
       near that line the floor is hidden by the plate)
    -> both planes refitted on the points near the line, the fold band left out
    -> the ends: the longest stretch along the line where both faces have points

Result: `Seam` with the line, its two ends, the face normals (toward the viewer) and the
bisector (out of the corner, between the faces: the direction a torch comes in along).

The method follows the user's earlier welding project (pac2026 weld/seam3d.py: two bevel planes
of a V groove, root = their intersection, ends from the inliers' histogram). What is new here is
the choice of the two faces: that project had a flat top with a groove below it, a fillet has a
floor and a wall.

Not covered: curved seams, a seam between curved faces, gaps between the plates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SeamParams:
    plane_tol: float = 0.003      # RANSAC inlier distance [m]
    ransac_iters: int = 200
    max_planes: int = 10
    min_plane_frac: float = 0.01  # a plane needs this share of the sampled points
    n_sample: int = 6000          # points used for the plane search
    min_angle_deg: float = 50.0   # the faces meet between this and 180 - this
    fold_band: float = 0.008      # points nearer than this to the line are not used [m]
    near_band: float = 0.050      # "next to the line": up to this far from it [m]
    refit_tol: float = 0.004      # distance to its plane for a point used in the refit [m]
    bin: float = 0.002            # step of the histogram along the line [m]
    min_bin_frac: float = 0.08    # a bin counts when it has this share of the median bin
    max_gap_bins: int = 3         # holes this long do not end the seam
    end_margin: float = 0.0       # taken off each end [m]
    min_support: int = 60         # points of each face next to the line
    seed: int = 0


@dataclass
class Seam:
    a: np.ndarray                 # one end [m]
    b: np.ndarray                 # the other end
    direction: np.ndarray         # unit, a -> b
    normals: tuple                # the two face normals, toward the viewer
    bisector: np.ndarray          # unit, out of the corner
    angle_deg: float              # opening between the faces (90 for a square fillet)
    rms: float                    # residual of the two planes on their refit points [m]
    n_support: int                # points next to the line on the weaker face
    info: dict = field(default_factory=dict)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.b - self.a))

    def moved(self, T: np.ndarray) -> "Seam":
        """The same seam in another frame: T is the 4x4 transform from this frame to that one."""
        R, t = T[:3, :3], T[:3, 3]
        return Seam(R @ self.a + t, R @ self.b + t, R @ self.direction, tuple(R @ n for n in self.normals),
                    R @ self.bisector, self.angle_deg, self.rms, self.n_support, dict(self.info))


def depth_to_points(depth_m: np.ndarray, K, stride: int = 2, z_min: float = 0.05, z_max: float = 2.0) -> np.ndarray:
    """Depth image (z along the optical axis, metres; 0 or NaN = no value) -> points in the
    camera frame (x right, y down, z forward). K = 3x3 intrinsics or (fx, fy, cx, cy)."""
    K = np.asarray(K, float)
    fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if K.ndim == 2 else K
    d = np.asarray(depth_m, float)[::stride, ::stride]
    v, u = np.nonzero(np.isfinite(d) & (d > z_min) & (d < z_max))
    z = d[v, u]
    return np.stack([(u * stride - cx) * z / fx, (v * stride - cy) * z / fy, z], axis=1)


def refit_plane(P: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane through P: unit normal n and d with n . p + d = 0."""
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    return n, float(-n @ c)


def fit_plane(P: np.ndarray, tol: float, iters: int, rng) -> tuple[np.ndarray, float, np.ndarray] | None:
    """The plane with the most points within `tol` (3-point RANSAC, then a refit on them).
    Returns (n, d, inlier mask) or None."""
    if len(P) < 3:
        return None
    best, best_n = None, 0
    idx = rng.integers(0, len(P), size=(iters, 3))
    for i, j, k in idx:
        n = np.cross(P[j] - P[i], P[k] - P[i])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n = n / ln
        m = np.abs((P - P[i]) @ n) < tol
        c = int(m.sum())
        if c > best_n:
            best, best_n = m, c
    if best is None or best_n < 3:
        return None
    n, d = refit_plane(P[best])
    m = np.abs(P @ n + d) < tol
    return n, d, m


def _line(n1, d1, n2, d2, near) -> tuple[np.ndarray, np.ndarray]:
    """Intersection of two planes: the point on it closest to `near`, and its unit direction."""
    v = np.cross(n1, n2)
    v = v / np.linalg.norm(v)
    p = np.linalg.solve(np.array([n1, n2, v]), np.array([-d1, -d2, v @ near]))
    return p, v


def _dist_to_line(P, p0, v) -> np.ndarray:
    off = P - p0
    return np.linalg.norm(off - np.outer(off @ v, v), axis=1)


def detect_fillet(P: np.ndarray, params: SeamParams | None = None, view=(0.0, 0.0, 0.0),
                  why: list | None = None, expected=None, accept=None) -> Seam | None:
    """The fillet seam in the points P (N, 3). `view` is where the points were seen from in the
    same frame (the origin for camera-frame points): normals are turned toward it.
    `expected` = (point, radius): only a seam whose line passes within `radius` of `point` is
    taken. A scene has other inside corners (a bench standing on the floor is one); the robot
    knows roughly where the work is.
    `accept(point on the line, direction)` -> bool is a test of the caller's own on a candidate
    line (the same frame as P), e.g. "at the height the work is known to be at".
    Returns None when no pair of faces qualifies; the reason is appended to `why` if given."""
    pr = params or SeamParams()
    rng = np.random.default_rng(pr.seed)
    P = np.asarray(P, float)
    if len(P) < 200:
        return _no(why, "too few points")
    S = P[rng.choice(len(P), min(len(P), pr.n_sample), replace=False)]

    planes, rest = [], S
    for _ in range(pr.max_planes):
        if len(rest) < pr.min_plane_frac * len(S):
            break
        f = fit_plane(rest, pr.plane_tol, pr.ransac_iters, rng)
        if f is None or f[2].sum() < pr.min_plane_frac * len(S):
            break
        planes.append((f[0], f[1]))
        rest = rest[~f[2]]
    if len(planes) < 2:
        return _no(why, "fewer than two planes")

    view = np.asarray(view, float)
    centre = S.mean(axis=0)
    cos_max = np.cos(np.radians(pr.min_angle_deg))
    best = None
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            (n1, d1), (n2, d2) = planes[i], planes[j]
            if abs(n1 @ n2) > cos_max:
                continue
            p0, v = _line(n1, d1, n2, d2, centre)
            if expected is not None and _dist_to_line(np.asarray(expected[0], float)[None, :], p0, v)[0] > expected[1]:
                continue
            if accept is not None and not accept(p0, v):
                continue
            r = _dist_to_line(S, p0, v)
            band = (r > pr.fold_band) & (r <= pr.near_band)
            # score: how much of the line has points of BOTH faces beside it (4 mm steps). A floor
            # beside the plate has points near its line with the wall only past the wall's ends.
            # Only points IN FRONT of the other face count (normals toward the viewer): at an
            # outside corner, such as the front edge of a bench, each face lies behind the other.
            sv = (S - p0) @ v
            g1 = (S @ n1 + d1) * (1.0 if n1 @ (view - p0) > 0 else -1.0)
            g2 = (S @ n2 + d2) * (1.0 if n2 @ (view - p0) > 0 else -1.0)
            k1 = np.unique((sv[band & (np.abs(g1) < pr.plane_tol) & (g2 > pr.fold_band)] / 0.004).astype(int))
            k2 = np.unique((sv[band & (np.abs(g2) < pr.plane_tol) & (g1 > pr.fold_band)] / 0.004).astype(int))
            score = len(np.intersect1d(k1, k2))
            if best is None or score > best[0]:
                best = (score, i, j)
    if best is None or best[0] < 3:
        return _no(why, "no pair of planes at a fillet angle with points of both next to its line")
    (n1, d1), (n2, d2) = planes[best[1]], planes[best[2]]

    # Local refit, three rounds: the stretch of the line where both faces have points, then each
    # face fitted again on its own points in that stretch (a plane of its own there, so a floor
    # that the first search took for the plate is replaced by the plate), the fold left out.
    run, rms, m1, m2 = None, 0.0, None, None
    for _ in range(3):
        p0, v = _line(n1, d1, n2, d2, centre)
        r = _dist_to_line(P, p0, v)
        band = (r > pr.fold_band) & (r <= pr.near_band)
        if n1 @ (view - p0) < 0:                 # normals toward the viewer: the open side
            n1, d1 = -n1, -d1
        if n2 @ (view - p0) < 0:
            n2, d2 = -n2, -d2
        g1, g2 = P @ n1 + d1, P @ n2 + d2        # signed: positive in front of the face
        # each point to the nearer face, and only in front of the other one (a floor point just
        # past the end of the wall lies behind the plate's plane and belongs to neither)
        c1 = band & (np.abs(g1) < np.abs(g2)) & (g2 > pr.fold_band)
        c2 = band & (np.abs(g2) <= np.abs(g1)) & (g1 > pr.fold_band)
        if c1.sum() < pr.min_support or c2.sum() < pr.min_support:
            return _no(why, "a face has too few points next to the line")
        s_all = (P - p0) @ v
        lo = float(min(s_all[c1].min(), s_all[c2].min()))
        nb = int(np.ceil((max(s_all[c1].max(), s_all[c2].max()) - lo) / pr.bin)) + 1
        occ = np.ones(nb, bool)
        for c in (c1, c2):
            h = np.bincount(((s_all[c] - lo) / pr.bin).astype(int), minlength=nb)
            nz = h[h > 0]
            occ &= h >= max(3.0, pr.min_bin_frac * (np.median(nz) if len(nz) else 1.0))
        run = _longest_run(occ, pr.max_gap_bins)
        if run is None:
            return _no(why, "the two faces do not overlap along the line")
        sa, sb = lo + run[0] * pr.bin, lo + (run[1] + 1) * pr.bin
        inside = (s_all >= sa) & (s_all <= sb)
        fits = []
        for c, n_old in ((c1 & inside, n1), (c2 & inside, n2)):
            f = fit_plane(P[c], pr.plane_tol, pr.ransac_iters // 2, rng) if c.sum() >= pr.min_support else None
            if f is None or abs(f[0] @ n_old) < 0.85 or f[2].sum() < pr.min_support:
                return _no(why, "a face could not be fitted next to the line"
                           f" ({int(c.sum())} points, {0 if f is None else int(f[2].sum())} on a plane"
                           f"{'' if f is None else f', {np.degrees(np.arccos(min(1.0, abs(f[0] @ n_old)))):.0f} deg off'})")
            fits.append((f[0], f[1], np.flatnonzero(c)[f[2]]))
        (n1, d1, m1), (n2, d2, m2) = fits
        res = np.concatenate([P[m1] @ n1 + d1, P[m2] @ n2 + d2])
        rms = float(np.sqrt(np.mean(res * res)))

    p0, v = _line(n1, d1, n2, d2, centre)
    # normals toward the viewer
    if n1 @ (view - p0) < 0:
        n1, d1 = -n1, -d1
    if n2 @ (view - p0) < 0:
        n2, d2 = -n2, -d2
    s1, s2 = (P[m1] - p0) @ v, (P[m2] - p0) @ v
    sa, sb = max(s1.min(), s2.min()) + pr.end_margin, min(s1.max(), s2.max()) - pr.end_margin
    if sb - sa < 4 * pr.bin:
        return _no(why, "the seam is shorter than four bins")
    bis = n1 + n2
    bis = bis / np.linalg.norm(bis)
    angle = float(np.degrees(np.arccos(np.clip(-(n1 @ n2), -1.0, 1.0))))   # opening between the faces
    return Seam(p0 + sa * v, p0 + sb * v, v, (n1, n2), bis, angle, rms, int(min(len(m1), len(m2))),
                {"planes_found": len(planes), "n_points": int(len(P)), "n_face": (len(m1), len(m2))})


def _no(why, reason: str) -> None:
    if why is not None:
        why.append(reason)
    return None


def _longest_run(occ: np.ndarray, max_gap: int) -> tuple[int, int] | None:
    """First and last index of the longest stretch of True, holes of up to max_gap allowed."""
    best, start, last = None, None, None
    for i, o in enumerate(occ):
        if not o:
            continue
        if start is None or i - last - 1 > max_gap:
            start = i
        last = i
        if best is None or last - start > best[1] - best[0]:
            best = (start, last)
    return best


def seam_error(seam_true: Seam, pts: np.ndarray) -> dict:
    """Where the points `pts` (N, 3) are relative to a seam, in the plane across it:
    `along` position on the line from end a [m], `cross` offset sideways (perpendicular to the
    bisector and the line), `off` distance out of the corner along the bisector."""
    v, bis = seam_true.direction, seam_true.bisector
    side = np.cross(v, bis)
    rel = np.asarray(pts, float) - seam_true.a
    return {"along": rel @ v, "cross": rel @ side, "off": rel @ bis}


def add_depth_noise(depth_m: np.ndarray, rng, sigma_at: float = 0.003, at: float = 0.5, quant: float = 0.001,
                    z_min: float = 0.30, edge: float = 0.006) -> np.ndarray:
    """A structured-light depth camera, roughly: noise that grows with the square of the range
    (`sigma_at` metres at `at` metres), whole millimetres, nothing nearer than `z_min`, and no
    value where the depth jumps by more than `edge` between neighbours. The figures are the
    spec-sheet level ones in docs/design/sensors.md 6, not measured on the robot's camera."""
    d = np.array(depth_m, float)
    ok = np.isfinite(d) & (d > 0)
    d = np.where(ok, d + rng.normal(0.0, 1.0, d.shape) * sigma_at * (d / at) ** 2, 0.0)
    d = np.round(d / quant) * quant
    gy, gx = np.gradient(np.where(ok, depth_m, 0.0))
    d[(np.abs(gx) > edge) | (np.abs(gy) > edge) | (d < z_min) | ~ok] = 0.0
    return d
