"""The seam as a line in the arm camera's colour picture, and the tip's offset from it (numpy only).

During the pass the tip is about 0.12 m in front of the camera, inside the depth camera's blind
range (0.3 m), but the colour picture shows the seam and the tool tip together. A keypoint model
(YOLO pose, rl/scripts/weld_seam_train.py) gives points along the seam; here they become a line
and the line becomes a sideways correction for the tip.

The camera sits on link4 and the tip on joint5's axis, so the tip is at a FIXED place in the
picture whatever the arm does: it does not have to be detected, only computed once from the URDF.
"""
from __future__ import annotations

import numpy as np


def fit_line(pts, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Line through 2D points (total least squares): a point on it and its unit normal. The normal
    points down the picture (v > 0), or right if the line is vertical, so that signed distances
    from two fits of nearly the same line can be compared."""
    pts = np.asarray(pts, float)
    w = np.ones(len(pts)) if weights is None else np.asarray(weights, float)
    c = (pts * w[:, None]).sum(0) / w.sum()
    d = np.linalg.svd((pts - c) * np.sqrt(w)[:, None], full_matrices=False)[2][0]
    n = np.array([-d[1], d[0]])
    if n[1] < -1e-9 or (abs(n[1]) <= 1e-9 and n[0] < 0):
        n = -n
    return c, n


def project(K, p_cam) -> np.ndarray:
    """Pinhole projection of points in the optical frame (x right, y down, z forward). K = (fx, fy, cx, cy)."""
    p = np.atleast_2d(np.asarray(p_cam, float))
    return np.stack([K[0] * p[:, 0] / p[:, 2] + K[2], K[1] * p[:, 1] / p[:, 2] + K[3]], axis=1)


def tip_offset(line, tip_px) -> float:
    """Signed distance [px] of the tip from the line (positive: the tip is on the normal's side)."""
    p0, n = line
    return float((np.asarray(tip_px, float) - p0) @ n)


def side_correction(measured, expected, tip_px, tip_depth: float, fx: float, R_cam: np.ndarray) -> np.ndarray:
    """How far the tip should be moved [m, in the frame R_cam maps the optical frame into] so that
    the seam appears where the plan expects it relative to the tip.
    measured: line fitted to the model's points in the picture; expected: the planned seam
    projected with the nominal arm pose; both as (point, normal). The move is across the seam
    in the picture's plane; along the optical axis nothing can be seen and nothing is corrected."""
    n = expected[1]
    m_p0, m_n = measured
    if m_n @ n < 0:
        m_n = -m_n
    err_px = tip_offset((m_p0, m_n), tip_px) - tip_offset(expected, tip_px)
    return R_cam @ np.array([n[0], n[1], 0.0]) * (-err_px * tip_depth / fx)
