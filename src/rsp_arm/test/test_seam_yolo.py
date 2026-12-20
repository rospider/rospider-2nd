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


def test_ends_left_is_start_and_cut_at_border():
    from rsp_arm.seam_yolo import Keypoints, seam_ends
    xy = np.stack([np.linspace(500, 2, 11), np.linspace(300, 200, 11)], 1)   # given right to left, left end on the border
    e = seam_ends(Keypoints(xy, 0.9, np.linspace(0.1, 1.0, 11)), W, H)
    assert e.start[0] < e.end[0] and e.xy[0, 0] == 2 and e.kconf[0] == 1.0
    assert e.start_cut and not e.end_cut
    e = seam_ends(Keypoints(xy[::-1] + [100, 0], 0.9, np.ones(11)), W, H)   # left end 102 px in, right end 39 px
    assert not e.start_cut and e.end_cut                                     # (along the line) from the border
    e = seam_ends(Keypoints(xy + [60, -40], 0.9, np.ones(11)), W, H)         # both ends well inside
    assert not e.start_cut and not e.end_cut


def test_seam_from_plan_follows_a_moved_jig_without_depth():
    """12/20: the keypoint rays meet the planned floor face; the jig moved 15 mm and turned 4 deg on the floor."""
    from rsp_arm.seam import Seam
    from rsp_arm.seam_yolo import seam_from_plan
    Kc = (418.26, 419.13, 326.03, 189.92)
    # camera 0.30 m up, 0.15 m ahead, looking forward and 50 deg down (base_link: x ahead, y left, z up)
    p = math.radians(50.0)
    fwd = np.array([math.cos(p), 0.0, -math.sin(p)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, down, fwd], 1)          # optical: x right, y down, z forward
    T[:3, 3] = [0.15, 0.0, 0.30]
    z0 = 0.065
    n_h, n_v = np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])
    bis = (n_h + n_v) / np.linalg.norm(n_h + n_v)
    plan = Seam(np.array([0.34, 0.12, z0]), np.array([0.34, -0.12, z0]), np.array([0.0, -1.0, 0.0]),
                (n_h, n_v), bis, 90.0, 0.0, 999)
    yaw = math.radians(4.0)                              # the real seam: 15 mm farther, turned 4 deg
    dr = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    c = np.array([0.355, 0.0, z0])
    pts = [c + s * dr for s in np.linspace(-0.08, 0.08, 11)]
    Ti = np.linalg.inv(T)
    kp = []
    for P in pts:
        q = Ti[:3, :3] @ P + Ti[:3, 3]
        kp.append([Kc[0] * q[0] / q[2] + Kc[2], Kc[1] * q[1] / q[2] + Kc[3]])
    s = seam_from_plan(np.array(kp), plan, Kc, T)
    assert s is not None and s.info["source"] == "yolo+plan"
    m = 0.5 * (s.a + s.b)
    assert np.linalg.norm(m - c) < 1e-6
    assert abs(abs(float(s.direction @ dr)) - 1.0) < 1e-9
    why = []
    assert seam_from_plan(np.array(kp[:3]), plan, Kc, T, why=why) is None and why


def test_seam_from_plan_drops_keypoints_past_the_plate_end():
    """12/20 run 11: at the plate's end the model still gives all 11 keypoints, the ones past the end on the floor
    bent the line ~10 mm. Those past the planned seam's end are dropped; the line through the rest is right."""
    from rsp_arm.seam import Seam
    from rsp_arm.seam_yolo import seam_from_plan
    Kc = (418.26, 419.13, 326.03, 189.92)
    p = math.radians(50.0)
    fwd = np.array([math.cos(p), 0.0, -math.sin(p)])
    right = np.array([0.0, -1.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(fwd, right), fwd], 1)
    T[:3, 3] = [0.15, 0.0, 0.30]
    z0 = 0.065
    n_h, n_v = np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])
    bis = (n_h + n_v) / np.linalg.norm(n_h + n_v)
    plan = Seam(np.array([0.34, 0.02, z0]), np.array([0.34, -0.38, z0]), np.array([0.0, -1.0, 0.0]),
                (n_h, n_v), bis, 90.0, 0.0, 999)             # the plate starts at y 0.02
    pts = [np.array([0.34, y, z0]) for y in np.linspace(0.02, -0.06, 6)]          # on the plate: on the seam
    pts += [np.array([0.34 + 0.25 * (y - 0.02), y, z0]) for y in np.linspace(0.035, 0.08, 5)]   # past it: off
    Ti = np.linalg.inv(T)
    kp = []
    for P in pts:
        q = Ti[:3, :3] @ P + Ti[:3, 3]
        kp.append([Kc[0] * q[0] / q[2] + Kc[2], Kc[1] * q[1] / q[2] + Kc[3]])
    kp = np.array(kp)
    bent = seam_from_plan(kp, plan, Kc, T, ends=None)
    s = seam_from_plan(kp, plan, Kc, T)
    off = lambda sm: abs(float(0.5 * (sm.a + sm.b)[0]) - 0.34)    # noqa: E731
    assert off(bent) > 0.003
    assert off(s) < 1e-6 and s.n_points == 6 if hasattr(s, "n_points") else off(s) < 1e-6
