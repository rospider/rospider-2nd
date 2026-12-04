"""rsp_arm.seam_yolo.seam_from_keypoints: keypoints along a known inside corner in a synthetic depth
picture give the corner's 3D line, its faces and bisector (no model needed)."""
import math

import numpy as np

from rsp_arm.seam_yolo import seam_from_keypoints

W, H = 640, 400
F = W / 2 / math.tan(1.288 / 2)
K = (F, F, (W - 1) / 2, (H - 1) / 2)
FLOOR_Y, WALL_Z = 0.10, 0.40          # camera optical frame: floor 0.10 m below (y down), wall 0.40 m ahead


def corner_depth():
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dy = (v - K[3]) / K[1]
    z_floor = np.where(dy > 1e-6, FLOOR_Y / np.maximum(dy, 1e-6), np.inf)
    return np.where(z_floor < WALL_Z, z_floor, WALL_Z)


def test_corner_line_and_bisector():
    D = corner_depth()
    v_seam = K[3] + K[1] * FLOOR_Y / WALL_Z
    kp = np.stack([np.linspace(K[2] - 150, K[2] + 150, 11), np.full(11, v_seam)], 1)
    why = []
    s = seam_from_keypoints(kp, D, K, np.eye(4), why=why)
    assert s is not None, why
    for p in (s.a, s.b):
        assert abs(p[1] - FLOOR_Y) < 0.002 and abs(p[2] - WALL_Z) < 0.002
    assert abs(abs(s.direction[0]) - 1) < 1e-3
    want = np.array([0.0, -1.0, -1.0]) / math.sqrt(2)
    assert np.degrees(math.acos(min(1.0, s.bisector @ want))) < 3.0
    assert abs(s.angle_deg - 90.0) < 3.0
    half = 150 * WALL_Z / K[0]                       # 150 px either side of the middle
    assert abs(s.length - 2 * half) < 0.004


def test_flat_is_rejected():
    D = np.full((H, W), 0.4)
    kp = np.stack([np.linspace(200, 440, 11), np.full(11, 200.0)], 1)
    why = []
    assert seam_from_keypoints(kp, D, K, np.eye(4), why=why) is None and why


def test_outside_edge_is_rejected():
    # a box's front top edge (convex): top face y = 0.10 for z 0.40..0.60, front face z = 0.40 below it
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dy = (v - K[3]) / K[1]
    z_top = np.where(dy > 1e-6, FLOOR_Y / np.maximum(dy, 1e-6), np.inf)
    D = np.where((z_top >= WALL_Z) & (z_top <= 0.60), z_top, np.where(WALL_Z * dy > FLOOR_Y, WALL_Z, 2.0))
    v_edge = K[3] + K[1] * FLOOR_Y / WALL_Z
    kp = np.stack([np.linspace(K[2] - 150, K[2] + 150, 11), np.full(11, v_edge)], 1)
    why = []
    assert seam_from_keypoints(kp, D, K, np.eye(4), why=why) is None
    assert any("outside" in w for w in why), why
