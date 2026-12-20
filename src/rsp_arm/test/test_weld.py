"""weld.py: planning a fillet pass and judging it (no simulator)."""
import math
from pathlib import Path

import numpy as np

from rsp_arm.kinematics import Arm
from rsp_arm.seam import Seam
from rsp_arm.weld import PASS, WeldParams, angles, plan_weld, score, tool_axis, view_pose

URDF = Path(__file__).resolve().parents[3] / "src/rsp_description/urdf/rospider.urdf"
N1, N2 = np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])


def fillet(x=0.33, z=-0.05, length=0.15):
    return Seam(np.array([x, length / 2, z]), np.array([x, -length / 2, z]), np.array([0.0, -1.0, 0.0]), (N1, N2),
                (N1 + N2) / math.sqrt(2), 90.0, 0.0, 0)


def test_pass_in_reach_is_planned_at_the_bisector_pitch():
    arm, seam = Arm(URDF, tool=0.046), fillet()
    pr = WeldParams(rate=5.0)
    plan = plan_weld(arm, seam, pr)
    assert plan.ok and abs(math.degrees(plan.pitch) - 45.0) < 1e-6
    weld = plan.Q[plan.phase == PASS]
    tips = np.array([arm.fk(q)[0] for q in weld])
    want = seam.a + pr.standoff * seam.bisector
    # every tip target lies on the line `standoff` out of the corner
    rel = tips - want
    off_line = rel - np.outer(rel @ seam.direction, seam.direction)
    assert np.abs(off_line).max() < 1e-4
    assert np.abs(np.diff(weld, axis=0)).max() < pr.max_joint_step    # no jump between solutions in the pass


def test_work_angle_is_zero_on_the_centre_line_and_travel_angle_grows_to_the_sides():
    arm, seam = Arm(URDF, tool=0.046), fillet()
    plan = plan_weld(arm, seam, WeldParams(rate=5.0))
    weld = plan.Q[plan.phase == PASS]
    mid = weld[len(weld) // 2]
    work, travel = angles(seam, tool_axis(arm, mid))
    assert work < 1.5 and abs(travel) < 1.5
    assert abs(angles(seam, tool_axis(arm, weld[0]))[1]) > 5.0      # five joints: the tool turns with joint1


def test_seam_out_of_reach_is_refused_with_a_reason():
    plan = plan_weld(Arm(URDF, tool=0.046), fillet(x=0.55), WeldParams(rate=5.0))
    assert not plan.ok and "out of reach" in plan.reason and len(plan.Q) == 0


def test_score_of_a_perfect_and_of_an_offset_pass():
    arm, seam = Arm(URDF, tool=0.046), fillet()
    pr = WeldParams(rate=5.0)
    plan = plan_weld(arm, seam, pr)
    m = plan.phase == PASS
    tips = np.array([arm.fk(q)[0] for q in plan.Q[m]])
    axes = np.array([tool_axis(arm, q) for q in plan.Q[m]])
    t = np.arange(m.sum()) / pr.rate
    s = score(seam, tips, axes, t, pr.standoff)
    assert s["side_rms_mm"] < 0.1 and abs(s["off_mean_mm"]) < 0.1 and s["cover_pct"] > 90
    assert abs(s["speed_mean_mm_s"] - 10.0) < 0.5
    side = np.cross(seam.direction, seam.bisector)
    s = score(seam, tips + 0.003 * side, axes, t, pr.standoff)
    assert abs(s["side_mean_mm"] - 3.0) < 0.1 and s["cover_pct"] < 5


def test_view_pose_looks_at_the_seam_from_beyond_the_depth_cameras_blind_range():
    cam = Arm(URDF, tip="depth_cam_frame")
    target = np.array([0.33, 0.0, -0.05])
    q, miss, dist = view_pose(cam, target)
    p, R = cam.fk(q)
    assert dist > 0.33 and miss < 0.02
    assert np.linalg.norm(np.cross(target - p, R[:, 2])) < 0.02       # the optical axis passes the target
    assert view_pose(cam, np.array([0.30, 0.0, 0.02]), min_dist=0.33) is None   # too close to be seen


def test_image_line_and_side_correction():
    from rsp_arm.seam_image import fit_line, project, side_correction, tip_offset
    K = (426.0, 426.0, 319.5, 199.5)
    pts = np.array([[100.0, 300.0], [300.0, 310.0], [500.0, 320.0]])
    p0, n = fit_line(pts)
    assert abs(np.abs((pts - p0) @ n).max()) < 1e-9 and n[1] > 0
    # the tip 0.116 m ahead of the camera, 2 mm above (picture's up) where the plan wants it
    tip_px = project(K, [0.04, 0.02, 0.116])[0]
    expected = fit_line(project(K, [[-0.05, 0.020, 0.119], [0.05, 0.020, 0.119]]))
    measured = fit_line(project(K, [[-0.05, 0.022, 0.119], [0.05, 0.022, 0.119]]))   # the seam is 2 mm lower
    move = side_correction(measured, expected, tip_px, 0.116, K[0], np.eye(3))
    assert abs(move[1] - 0.002) < 2e-4 and abs(move[0]) < 1e-6 and move[2] == 0.0   # go 2 mm down the picture
    assert abs(tip_offset(measured, tip_px) - tip_offset(expected, tip_px) + 0.002 / 0.119 * K[1]) < 0.05


def test_soft_pitch_plan_keeps_the_given_direction_and_reaches_every_point():
    # 12/20: left to right only (direction "a_to_b"), the tool pitch free within soft_pitch_deg
    arm, seam = Arm(URDF, tool=0.046), fillet()
    pr = WeldParams(rate=5.0, soft_pitch_deg=25.0, direction="a_to_b")
    plan = plan_weld(arm, seam, pr)
    assert plan.ok and not plan.reversed
    tips = np.array([arm.fk(q)[0] for q in plan.Q[plan.phase == PASS]])
    assert tips[0][1] > tips[-1][1]                                   # from seam.a (+y) toward seam.b
    want = seam.a + pr.standoff * seam.bisector
    rel = tips - want
    assert np.abs(rel - np.outer(rel @ seam.direction, seam.direction)).max() < 3e-4
    pitch = [arm.pose(q)[3] for q in plan.Q[plan.phase == PASS]]
    assert max(abs(p - plan.pitch) for p in pitch) <= math.radians(25.0) + 1e-9
