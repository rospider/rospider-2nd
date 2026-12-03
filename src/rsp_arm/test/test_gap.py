import math
from pathlib import Path

import numpy as np

from rsp_arm.gap import beam_in_camera, depth_at, fit_beam, mm_per_px, pixel_ray, pose, project, seam_gap, triangulate
from rsp_arm.kinematics import Arm
from rsp_arm.seam import Seam

URDF = Path(__file__).resolve().parents[2] / "rsp_description" / "urdf" / "rospider.urdf"
K = np.array([[449.0, 0, 320.0], [0, 449.0, 200.0], [0, 0, 1]])   # Aurora 930, 640 x 400, 71 deg wide


def square_fillet():
    """Floor z = 0 (normal +z) and a wall y = 0 (normal +y), seam along +x from 0 to 0.15 m."""
    s2 = math.sqrt(0.5)
    return Seam(np.zeros(3), np.array([0.15, 0, 0]), np.array([1.0, 0, 0]),
                (np.array([0, 0, 1.0]), np.array([0, 1.0, 0])), np.array([0, s2, s2]), 90.0, 0.0, 100)


def test_gap_of_a_point_out_of_the_corner():
    seam = square_fillet()
    s2 = math.sqrt(0.5)
    g = seam_gap(seam, np.array([0.05, 0.003 * s2, 0.003 * s2]))     # 3 mm out along the bisector
    assert abs(g.along - 0.05) < 1e-12 and abs(g.frac - 1 / 3) < 1e-12
    assert abs(g.standoff - 0.003) < 1e-12 and abs(g.side) < 1e-12 and abs(g.dist - 0.003) < 1e-12
    assert abs(g.faces[0] - 0.003 * s2) < 1e-12 and abs(g.faces[1] - 0.003 * s2) < 1e-12


def test_gap_side_is_across_the_seam():
    seam = square_fillet()
    s2 = math.sqrt(0.5)
    g = seam_gap(seam, np.array([0.02, 0.004 * s2, -0.004 * s2]))   # 4 mm across, standoff 0
    assert abs(abs(g.side) - 0.004) < 1e-12 and abs(g.standoff) < 1e-12
    assert g.faces[0] < 0 < g.faces[1]                               # below the floor's plane


def test_triangulation_finds_the_spot_on_the_beam():
    o, d = np.array([0.03, 0.04, 0.10]), np.array([-0.05, -0.1, 1.0])
    d = d / np.linalg.norm(d)
    for t in (0.03, 0.05, 0.08):
        p = o + t * d
        got, t_got, miss = triangulate(K, project(K, p), o, d)
        assert np.linalg.norm(got - p) < 1e-9 and abs(t_got - t) < 1e-9 and miss < 1e-9
    # a spot that is not on the beam shows as a miss
    _, _, miss = triangulate(K, project(K, o + 0.05 * d + np.array([0.01, 0, 0])), o, d)
    assert miss > 0.002


def test_mm_per_px_grows_when_the_camera_looks_along_the_beam():
    o = np.array([0.03, 0.0, 0.10])
    side = mm_per_px(K, o, np.array([-0.5, 0.0, 1.0]), 0.05)
    along = mm_per_px(K, o, np.array([-0.1, 0.0, 1.0]), 0.05)
    assert 0 < side < along


def test_pixel_ray_is_the_inverse_of_project():
    p = np.array([0.02, -0.03, 0.4])
    assert np.linalg.norm(pixel_ray(K, project(K, p)) - p / np.linalg.norm(p)) < 1e-12


def test_beam_in_camera_does_not_depend_on_joints_2_to_4_or_link_lengths():
    """Camera on link4, tool on link5: only joint5 and the short link4 -> link5 part are between them."""
    cam, tool = Arm(URDF, tip="depth_cam_frame"), Arm(URDF, tool=(0.014, 0.0, 0.157))
    exit_, dir_ = np.zeros(3), np.array([0.0, 0.0, 1.0])
    q = np.array([0.1, -0.6, -0.9, -0.5, 0.0])
    o1, d1 = beam_in_camera(pose(cam, q[:4]), pose(tool, q), exit_, dir_)
    q2 = q + np.array([0.3, 0.2, -0.3, 0.25, 0.0])
    o2, d2 = beam_in_camera(pose(cam, q2[:4]), pose(tool, q2), exit_, dir_)
    assert np.linalg.norm(o1 - o2) < 1e-9 and np.linalg.norm(d1 - d2) < 1e-9
    # joint5 does move it
    o4, _ = beam_in_camera(pose(cam, q[:4]), pose(tool, q + [0, 0, 0, 0, 0.3]), exit_, dir_)
    assert np.linalg.norm(o1 - o4) > 0.003


def test_beam_calibrated_from_spots_on_a_board():
    """The beam line in the camera frame, from spots seen at several distances (depth noise 1 mm)."""
    rng = np.random.default_rng(1)
    o, d = np.array([0.02, 0.05, 0.22]), np.array([-0.02, -0.15, 1.0])
    d = d / np.linalg.norm(d)
    P = np.array([o + t * d for t in (0.10, 0.15, 0.20, 0.25, 0.30)]) + rng.normal(0, 0.001, (5, 3))
    p0, d_fit, rms = fit_beam(P)
    assert np.degrees(np.arccos(abs(d_fit @ d))) < 1.0 and rms < 0.002
    assert d_fit @ d > 0                                   # pointing away from the camera, like the beam
    # the exit as the point of the fitted line nearest the true exit
    assert np.linalg.norm(np.cross(o - p0, d_fit)) < 0.003


def test_depth_at_skips_holes():
    D = np.full((10, 10), 0.4)
    D[4:7, 4:7] = 0.0
    D[5, 5] = np.nan
    assert depth_at(D, (5, 5), r=2) == 0.4
    assert math.isnan(depth_at(np.zeros((5, 5)), (2, 2)))
