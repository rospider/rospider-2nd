import math
from pathlib import Path

import numpy as np

from rsp_arm.follow import TICK, Servo, arc_length, follow, line_path, nearest, plan
from rsp_arm.kinematics import Arm

URDF = Path(__file__).resolve().parents[2] / "rsp_description" / "urdf" / "rospider.urdf"


def test_zero_pose_points_up():
    arm = Arm(URDF)
    p, R = arm.fk(np.zeros(5))
    # joint1 origin 0.0826 above base_link, then 0.043 + 0.080 + 0.0806 + 0.0495 + 0.080 straight up
    assert abs(p[2] - (0.082583 + 0.043027 + 0.08 + 0.080556 + 0.049547 + 0.08)) < 2e-3
    assert abs(arm.pose(np.zeros(5))[3] + math.pi / 2) < 0.02      # tool axis straight up = pitch -90 deg


def test_ik_returns_to_the_pose_it_was_given():
    arm = Arm(URDF)
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = np.array([rng.uniform(-1, 1), -rng.uniform(0.2, 1.2), -rng.uniform(0.3, 1.5), -rng.uniform(0.2, 1.2), 0.0])
        want = arm.pose(q)
        got, ok = arm.ik(want[:3], want[3], q + rng.uniform(-0.15, 0.15, 5) * [1, 1, 1, 1, 0])
        assert ok
        assert np.abs(arm.pose(got) - want).max() < 3e-4


def test_out_of_reach_is_reported():
    arm = Arm(URDF)
    _, ok = arm.ik([0.60, 0.0, 0.0], math.radians(60), [0, -0.8, -0.8, -0.5, 0])
    assert not ok


def test_length_scale_moves_the_tip():
    q = [0.2, -0.7, -0.9, -0.6, 0.0]
    a, b = Arm(URDF).fk(q)[0], Arm(URDF, length_scale=1.1).fk(q)[0]
    assert 0.01 < np.linalg.norm(a - b) < 0.05


def test_servo_play_and_ticks():
    s = Servo(deadband=np.full(5, 2.0), lag_s=0.01)
    s.reset(np.zeros(5))
    for _ in range(200):
        s.step(np.full(5, 1.5 * TICK), 0.001)      # inside the deadband: does not move
    assert np.abs(s.q).max() < 1e-9
    for _ in range(500):
        s.step(np.full(5, 10.2 * TICK), 0.001)     # rounds to 10 ticks, stops 2 ticks short
    assert np.allclose(s.q, 8 * TICK, atol=1e-4)


def test_nearest_on_a_line():
    path = line_path([0, 0, 0], [0.2, 0, 0], 0.002)
    s, c, tan = nearest(path, arc_length(path), np.array([0.05, 0.003, 0.001]))
    assert abs(s - 0.05) < 1e-9 and np.allclose(c, [0.05, 0, 0]) and np.allclose(tan, [1, 0, 0])


def test_follow_with_an_ideal_servo_stays_on_the_line():
    arm = Arm(URDF)
    path = line_path([0.22, -0.03, 0.0], [0.22, 0.03, 0.0], 0.002)
    pitch = math.radians(70)
    assert plan(arm, path, pitch)[1].all()
    r = follow(arm, path, pitch, speed=0.010, deadband=(0.0, 0.0), lag_s=0.02)
    assert r["side_rms"] < 0.0015 and r["height_rms"] < 0.0015     # only the 0.24 deg ticks are left
    assert abs(r["speed_mean"] - 0.010) < 0.001


def test_servo_limits_narrow_the_urdf_limits():
    arm = Arm(URDF).clamp_to_servos(URDF.parents[1] / "config" / "servos_arm.yaml")
    pulse = math.radians(240) / 1000
    assert abs(arm.lower[3] - (80 - 500) * pulse) < 1e-9          # ID 22 stops at 80
    assert abs(arm.upper[0] - (980 - 500) * pulse) < 1e-9         # ID 19 stops at 980
    assert abs(arm.lower[1] + 2.09) < 0.01                         # ID 20: the URDF's limit stays


def test_freeze_holds_the_joint_and_reaches_the_position():
    # 12/10: joint2 replaced by a rigid mock-up (hardware/arm_servo_mock): ik keeps it and solves the position
    arm = Arm(URDF).freeze(1, -math.pi / 2)
    q_true = np.array([0.2, -math.pi / 2, 1.0, -1.4, 0.0])
    want = arm.pose(q_true)
    got, ok = arm.ik(want[:3], want[3] + math.radians(5), [0.0, 0.3, 0.8, -1.2, 0.0])
    assert ok
    assert got[1] == -math.pi / 2
    assert np.abs(arm.fk(got)[0] - want[:3]).max() < 3e-4
    # a pitch the held arm cannot take at that point is refused
    _, ok = arm.ik(want[:3], want[3] + math.radians(40), got)
    assert not ok


def test_ik_soft_hits_the_point_and_moves_the_joints_less_near_the_stretched_pose():
    # 12/20: a straight line near full reach, pitch 40 deg (the 340 mm weld). Held pitch swings the elbow;
    # the soft pitch reaches every point exactly with far less joint travel and the pitch within its band.
    arm = Arm(URDF)
    pitch = math.radians(40.0)
    q0 = np.array([-0.35, -0.55, -0.45, -1.25, 0.0])
    p0 = arm.fk(q0)[0]
    pts = [p0 + np.array([0.0, 0.002 * i, 0.003 * math.sin(i / 3.0)]) for i in range(60)]
    q0, ok = arm.ik(p0, pitch, q0)
    assert ok

    def travel(f):
        q, Q, bad = q0.copy(), [], 0
        for p in pts:
            qn, ok = f(p, q)
            if ok:
                q = qn
                assert np.linalg.norm(arm.fk(q)[0] - p) < 3e-4
            bad += not ok
            Q.append(q.copy())
        return bad, np.abs(np.diff(np.array(Q)[:, 1:4], axis=0)).sum(), Q

    bad_hard, hard, _ = travel(lambda p, q: arm.ik(p, pitch, q))
    bad_soft, soft, Q = travel(lambda p, q: arm.ik_soft(p, pitch, q, rest=q0))
    assert bad_soft == 0 and bad_hard > 0          # held pitch loses some points next to the straight elbow
    assert soft < hard
    assert all(abs(arm.pose(q)[3] - pitch) <= math.radians(12.0) + 1e-9 for q in Q)
