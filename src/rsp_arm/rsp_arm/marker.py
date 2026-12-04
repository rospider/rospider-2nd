"""ArUco markers that mark a weld zone (docs/design/site-plan.md S4). No ROS here.

A weld zone carries one ArUco marker on a sign. What the marker means is a table entry (config
`weld_zones`): where the robot should stand to work, given in the MARKER's frame. So the robot finds
its working place from what its camera sees, not from the site's map or the simulator's truth.

Marker frame (OpenCV ArUco's): origin at the marker centre, x to the right and y up as one looks at
it, z out of the marker towards the viewer. A stand offset (sx, sz) is a point sx to the right and sz in
front of the marker; the robot faces back towards the marker's plane (along -z).

detect()          ids and corners in an image (OpenCV 4.5 and >= 4.7 APIs)
marker_pose()     camera <- marker, from the corners (solvePnP, IPPE square)
stand_pose_2d()   where to stand (x, y, yaw) in a 2D frame, from the marker's pose in that frame
"""
from __future__ import annotations

import math

import cv2
import numpy as np

DICTS = {"4x4_50": cv2.aruco.DICT_4X4_50, "5x5_100": cv2.aruco.DICT_5X5_100, "6x6_250": cv2.aruco.DICT_6X6_250}


def _dictionary(name: str):
    d = DICTS[name]
    return cv2.aruco.getPredefinedDictionary(d) if hasattr(cv2.aruco, "getPredefinedDictionary") else cv2.aruco.Dictionary_get(d)


def detect(image: np.ndarray, dictionary: str = "4x4_50") -> list[tuple[int, np.ndarray]]:
    """[(id, corners 4 x 2 float, clockwise from top-left)] for every marker found."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    d = _dictionary(dictionary)
    if hasattr(cv2.aruco, "ArucoDetector"):                     # OpenCV >= 4.7
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.ArucoDetector(d, params).detectMarkers(gray)
    else:                                                       # 4.5, 4.6
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=params)
    if ids is None:
        return []
    return [(int(i), c.reshape(4, 2).astype(np.float64)) for i, c in zip(ids.ravel(), corners)]


def marker_pose(corners: np.ndarray, size: float, K: np.ndarray, dist: np.ndarray | None = None):
    """(R 3x3, t 3) with p_camera = R @ p_marker + t, or None. Camera frame: x right, y down, z forward;
    marker frame: x right, y up, z towards the camera."""
    h = size / 2.0
    obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])     # TL, TR, BR, BL (y up, IPPE_SQUARE order)
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners, float), np.asarray(K, float), dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.ravel()


def reprojection_px(corners, size, K, R, t, dist=None) -> float:
    h = size / 2.0
    obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
    rvec, _ = cv2.Rodrigues(R)
    pts, _ = cv2.projectPoints(obj, rvec, t, np.asarray(K, float), np.zeros(5) if dist is None else np.asarray(dist, float))
    return float(np.max(np.linalg.norm(pts.reshape(4, 2) - np.asarray(corners, float), axis=1)))


def stand_pose_2d(T_frame_marker: np.ndarray, stand_offset: tuple[float, float]) -> tuple[float, float, float]:
    """T_frame_marker: 4x4 pose of the marker in a frame whose z is up (map, base_link). Returns the
    working place (x, y, yaw) in that frame: sx to the marker's right, sz in front of it, facing the
    marker's plane (the marker's -z projected on the floor)."""
    sx, sz = stand_offset
    p = T_frame_marker[:3, :3] @ np.array([sx, 0.0, sz]) + T_frame_marker[:3, 3]
    back = -T_frame_marker[:3, 2]
    return float(p[0]), float(p[1]), math.atan2(back[1], back[0])


def marker_png(marker_id: int, px: int = 400, dictionary: str = "4x4_50") -> np.ndarray:
    d = _dictionary(dictionary)
    return cv2.aruco.generateImageMarker(d, marker_id, px) if hasattr(cv2.aruco, "generateImageMarker") else cv2.aruco.drawMarker(d, marker_id, px)
