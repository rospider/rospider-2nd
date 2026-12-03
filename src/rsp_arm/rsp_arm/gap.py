"""How far the tool is from a fillet seam, and where (numpy only).

Two ways to get the tool's point, because the end effector is not chosen yet (board-plan.md 5):

  1. from the arm model: the tip of `Arm(urdf, tool=...)` at the commanded joint angles
     (forward kinematics). Works for any tool; its error is the arm model's error (servo
     resolution, sag, link lengths: 5 % longer links put the tip 14-17 mm off in the simulator,
     final-plan 8.2).
  2. measured in the image, for a tool that marks the surface with a light spot (a laser): the
     spot's pixel + the beam's line in the camera frame give the spot in 3D by triangulation.
     The camera is on link4 and a tool on link5, so the camera-to-beam transform holds only
     joint5 and the short link4 -> tool part, not joints 2-4: their angle and length errors do
     not enter. That short part is calibrated once with the camera itself (`fit_beam`).

Then `seam_gap` splits the point's offset from the seam (both in one frame, e.g. base_link):

  along     position along the seam from end a [m]; frac = along / length (outside 0..1 = past an end)
  side      across the seam, perpendicular to the bisector [m] (the "lateral" error of a pass)
  standoff  out of the corner along the bisector [m] (the torch-to-corner distance)
  dist      straight distance to the seam line [m]
  faces     signed distance to each face's plane, + on the open side [m]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .seam import Seam


@dataclass
class Gap:
    along: float
    frac: float
    side: float
    standoff: float
    dist: float
    faces: tuple[float, float]

    def as_dict(self) -> dict:
        return {"along": self.along, "frac": self.frac, "side": self.side, "standoff": self.standoff,
                "dist": self.dist, "face0": self.faces[0], "face1": self.faces[1]}


def seam_axes(seam: Seam) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(direction, side, bisector): a right-handed frame on the seam. side = bisector x direction
    made orthogonal, so side, bisector and direction are the pass's lateral, standoff and travel."""
    d = seam.direction / np.linalg.norm(seam.direction)
    b = seam.bisector - (seam.bisector @ d) * d
    b = b / np.linalg.norm(b)
    return d, np.cross(b, d), b


def seam_gap(seam: Seam, p) -> Gap:
    """Offset of point p from the seam, both in the same frame."""
    p = np.asarray(p, float)
    d, s, b = seam_axes(seam)
    r = p - seam.a
    along = float(r @ d)
    perp = r - along * d
    faces = tuple(float(n @ r) for n in seam.normals)
    return Gap(along, along / max(seam.length, 1e-9), float(perp @ s), float(perp @ b), float(np.linalg.norm(perp)),
               faces)


def pixel_ray(K, uv) -> np.ndarray:
    """Unit ray in the camera's optical frame (x right, y down, z forward) through pixel uv."""
    K = np.asarray(K, float).reshape(3, 3)
    v = np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.0])
    return v / np.linalg.norm(v)


def project(K, p_cam) -> np.ndarray:
    K = np.asarray(K, float).reshape(3, 3)
    p = np.asarray(p_cam, float)
    return np.array([K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]])


def triangulate(K, uv, beam_o, beam_d) -> tuple[np.ndarray, float, float]:
    """The spot of a beam seen at pixel uv. beam_o (exit) and beam_d (direction) in the camera's
    optical frame. Returns (spot in the camera frame, distance from the exit along the beam,
    miss = distance between the camera ray and the beam [m]; a large miss means the spot found
    is not on this beam: a reflection, another light, or a wrong beam model)."""
    r = pixel_ray(K, uv)
    o, d = np.asarray(beam_o, float), np.asarray(beam_d, float) / np.linalg.norm(beam_d)
    # closest points of the lines s*r (camera) and o + t*d (beam)
    a, b, c = r @ r, r @ d, d @ d
    w = -o
    den = a * c - b * b
    if abs(den) < 1e-12:
        raise ValueError("the camera ray is parallel to the beam")
    s = (b * (d @ w) - c * (r @ w)) / den
    t = (a * (d @ w) - b * (r @ w)) / den
    p_cam, p_beam = s * r, o + t * d
    return p_beam, float(t), float(np.linalg.norm(p_cam - p_beam))


def mm_per_px(K, beam_o, beam_d, t: float, dt: float = 1e-4) -> float:
    """How far along the beam [mm] one pixel of spot position means, at distance t from the exit:
    the resolution of the triangulated standoff. Small when the camera sees the beam from the side,
    large when it looks along it."""
    o, d = np.asarray(beam_o, float), np.asarray(beam_d, float) / np.linalg.norm(beam_d)
    du = np.linalg.norm(project(K, o + (t + dt) * d) - project(K, o + t * d))
    return float(dt / max(du, 1e-12) * 1e3)


def beam_in_camera(T_base_cam: np.ndarray, T_base_tool: np.ndarray, exit_in_tool, dir_in_tool) -> tuple:
    """The beam's exit and direction in the camera frame, from the two poses (4x4, base -> frame)."""
    T = np.linalg.inv(T_base_cam) @ T_base_tool
    return T[:3, :3] @ np.asarray(exit_in_tool, float) + T[:3, 3], T[:3, :3] @ np.asarray(dir_in_tool, float)


def fit_beam(P) -> tuple[np.ndarray, np.ndarray, float]:
    """The beam's line in the camera frame from spots (N, 3) measured on a flat board at several
    distances (spot pixel + depth there, board 0.3 m or more from the camera). Returns (a point on
    the line, its direction pointing away from the camera, rms distance of the spots [m]).
    This is the one calibration triangulation needs: the camera-to-beam geometry (link4 -> joint5
    -> tool mount) taken from the URDF scales with any error in those parts."""
    P = np.asarray(P, float)
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c)
    d = Vt[0] if Vt[0][2] >= 0 else -Vt[0]
    r = P - c
    rms = float(np.sqrt(np.mean(np.sum((r - np.outer(r @ d, d)) ** 2, axis=1))))
    return c, d, rms


def pose(arm, q) -> np.ndarray:
    """4x4 base -> tip of an rsp_arm Arm at joint angles q."""
    p, R = arm.fk(q)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def depth_at(depth_m: np.ndarray, uv, r: int = 2) -> float:
    """Median of the valid depth values in a (2r+1)^2 window around pixel uv; nan when none."""
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = depth_m.shape
    win = depth_m[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)]
    good = win[np.isfinite(win) & (win > 0)]
    return float(np.median(good)) if good.size else math.nan
