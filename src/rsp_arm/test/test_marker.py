"""rsp_arm.marker: a marker drawn into a synthetic camera image at a known pose is found, its pose is
recovered, and the working place computed from it lands where the table says."""
import math

import cv2
import numpy as np

from rsp_arm.marker import detect, marker_png, marker_pose, reprojection_px, stand_pose_2d

W, H = 640, 400
F = W / 2 / math.tan(1.288 / 2)
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1.0]])
SIZE = 0.12


def render(R, t, marker_id=7, quiet=0.25):
    """the marker (with a white quiet zone) seen by camera K at p_cam = R p_marker + t, grey background"""
    tex = marker_png(marker_id, 400)
    pad = int(400 * quiet)
    tex = cv2.copyMakeBorder(tex, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    s = SIZE * (1 + 2 * quiet)
    h = s / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)      # marker frame: y up
    pts, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, np.zeros(5))
    src = np.array([[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]], np.float32)
    M = cv2.getPerspectiveTransform(src, pts.reshape(4, 2).astype(np.float32))
    img = cv2.warpPerspective(tex, M, (W, H), borderValue=110)
    return img


def rot(axis, a):
    return cv2.Rodrigues(np.asarray(axis, float) * a)[0]


def test_detect_and_pose():
    # the marker faces the camera (its z towards it: camera <- marker flips y and z), turned 25 and 15 deg
    R = rot((0, 1, 0), math.radians(25)) @ rot((1, 0, 0), math.radians(-15)) @ np.diag([1.0, -1.0, -1.0])
    t = np.array([0.05, -0.03, 0.45])
    found = detect(render(R, t))
    assert [i for i, _ in found] == [7]
    Rm, tm = marker_pose(found[0][1], SIZE, K)
    assert np.linalg.norm(tm - t) < 0.006                     # 6 mm at 0.45 m
    ang = math.degrees(math.acos(np.clip((np.trace(Rm.T @ R) - 1) / 2, -1, 1)))
    assert ang < 3.0
    assert reprojection_px(found[0][1], SIZE, K, Rm, tm) < 1.5


def test_no_marker():
    assert detect(np.full((H, W), 120, np.uint8)) == []


def test_stand_pose():
    # marker on a sign facing -y of the map, 0.24 m up at (10.42, 7.86): its z (out) is -y, x is +x, y (up) is +z
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = (1, 0, 0), (0, 0, 1), (0, -1, 0)
    T[:3, 3] = (10.42, 7.86, 0.576)
    x, y, yaw = stand_pose_2d(T, (-0.42, 0.22))
    assert abs(x - 10.0) < 1e-9 and abs(y - 7.64) < 1e-9 and abs(yaw - math.pi / 2) < 1e-9


def test_r_to_quat_all_headings():
    # marker_node.R_to_quat must not blow up where w is small (facing -y in odom, 180 deg turns)
    import pytest
    mn = pytest.importorskip("rsp_arm.marker_node")       # needs rclpy (the ROS container)
    for yaw in np.radians(np.arange(-180, 181, 15)):
        for z_axis in (np.array([math.cos(yaw), math.sin(yaw), 0.0]),):
            y = np.array([0.0, 0.0, 1.0])
            R = np.stack([np.cross(y, z_axis), y, z_axis], 1)
            x, y_, z, w = mn.R_to_quat(R)
            assert abs(x * x + y_ * y_ + z * z + w * w - 1) < 1e-9
            assert np.allclose(mn.quat_to_R(x, y_, z, w), R, atol=1e-9)
