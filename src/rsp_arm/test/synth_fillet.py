"""A fillet joint seen by a depth camera, by ray casting (numpy only; for the tests and for
trying seam.py without a simulator).

Scene (frame W, z up): a floor at z = 0, a plate lying on it with its top at z = t, and a wall
standing on the plate. The wall's face toward the camera is the plane x = xw; the seam is the
line x = xw, z = t for y in [y0, y1].
"""
import numpy as np


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 camera -> world, camera axes x right, y down, z forward."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = eye
    return T


def render(T, K, size=(640, 400), t=0.006, xw=0.30, y=(-0.10, 0.10), plate_x=(0.10, 0.36), wall_h=0.08):
    """z-depth image [m] (0 where a ray hits nothing within 3 m) and the true seam ends in W."""
    w, h = size
    fx, fy, cx, cy = K
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], axis=-1)
    d = d_cam @ T[:3, :3].T                       # ray directions in W, z-depth = the ray's parameter
    o = T[:3, 3]
    best = np.full((h, w), np.inf)

    def hit(k, valid):
        nonlocal best
        best = np.where(valid & (k > 0) & (k < best), k, best)

    with np.errstate(divide="ignore", invalid="ignore"):
        k = (0.0 - o[2]) / d[..., 2]              # floor
        hit(k, np.isfinite(k))
        k = (t - o[2]) / d[..., 2]                # plate top
        p = o + k[..., None] * d
        hit(k, (p[..., 0] >= plate_x[0]) & (p[..., 0] <= xw) & (p[..., 1] >= y[0]) & (p[..., 1] <= y[1]))
        k = (plate_x[0] - o[0]) / d[..., 0]       # plate's front edge
        p = o + k[..., None] * d
        hit(k, (p[..., 2] >= 0) & (p[..., 2] <= t) & (p[..., 1] >= y[0]) & (p[..., 1] <= y[1]))
        k = (xw - o[0]) / d[..., 0]               # wall face
        p = o + k[..., None] * d
        hit(k, (p[..., 2] >= t) & (p[..., 2] <= t + wall_h) & (p[..., 1] >= y[0]) & (p[..., 1] <= y[1]))
    depth = np.where(np.isfinite(best) & (best < 3.0), best, 0.0)
    return depth, np.array([xw, y[0], t]), np.array([xw, y[1], t])
