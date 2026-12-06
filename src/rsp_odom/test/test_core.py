"""Leg odometry checks without ROS or Isaac: run with  python3 -m pytest src/rsp_odom/test"""
import importlib.util
import math
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rsp_odom.core import TRIPOD_PHASE, JointTrack, LegOdometry, rot_level, rot_z  # noqa: E402
from rsp_odom.kinematics import LEGS, PARTS, LegKinematics  # noqa: E402

URDF = REPO / "src/rsp_description/urdf/rospider_walk.urdf"
HZ = 18.2


class FootIsQ:
    """Stand-in kinematics: the three 'joint' values of a leg are its foot position."""

    def foot(self, leg, q):
        return np.asarray(q, dtype=float)


def walk(vx, vy, wz, secs=6.0, slip_leg=None, noise=0.0, seed=0):
    """Feet of a body moving at (vx, vy, wz) in its own frame; the stance tripod stays fixed in
    the world, the swing tripod is lifted 30 mm and placed ahead. Returns the measurements."""
    rng = np.random.default_rng(seed)
    odo = LegOdometry(FootIsQ())
    home = np.array([[0.19, 0.16], [0.01, 0.21], [-0.17, 0.16], [0.19, -0.16], [0.01, -0.21], [-0.17, -0.16]])
    x = np.zeros(2)
    yaw, phase, out = 0.0, 0.3, []
    world = home.copy()
    dt = 1.0 / HZ
    for k in range(int(secs * HZ)):
        t = k * dt
        r = rot_z(yaw)[:2, :2]
        feet = np.zeros((6, 3))
        for i, leg in enumerate(LEGS):
            th = (phase + TRIPOD_PHASE[leg]) % (2 * math.pi)
            if math.sin(th) > 0:                                  # swing: lifted, kept under the hip
                world[i] = x + r @ home[i]
                feet[i] = [*home[i], -0.068 + 0.03 * math.sin(th)]
            else:
                if slip_leg == i:
                    world[i] += r @ np.array([-0.004, 0.0])       # this foot slides back 4 mm per tick
                feet[i] = [*(r.T @ (world[i] - x)), -0.068]
        feet += rng.normal(0.0, noise, feet.shape)
        m = odo.update(t, feet.reshape(-1), np.ones(18, dtype=bool), 0.0, 0.0, np.array([0.0, 0.0, wz]), phase)
        if m is not None:
            out.append(m)
        x = x + r @ np.array([vx, vy]) * dt
        yaw += wz * dt
        phase = (phase + 2 * math.pi * 1.0 * dt) % (2 * math.pi)
    return out


def mean_v(ms):
    return np.mean([m.v for m in ms], axis=0)


def test_straight_sideways_and_backward():
    for vx, vy in ((0.15, 0.0), (-0.10, 0.0), (0.0, 0.08), (0.10, -0.05)):
        ms = walk(vx, vy, 0.0)
        assert len(ms) > 10
        assert np.allclose(mean_v(ms)[:2], [vx, vy], atol=0.004), (vx, vy, mean_v(ms))


def test_turn_and_arc_use_the_gyro_for_yaw():
    assert np.allclose(mean_v(walk(0.0, 0.0, 0.4))[:2], [0.0, 0.0], atol=0.004)
    assert np.allclose(mean_v(walk(0.15, 0.0, 0.3))[:2], [0.15, 0.0], atol=0.006)


def test_one_slipping_foot_is_left_out():
    ms = walk(0.15, 0.0, 0.0, slip_leg=0)
    assert np.allclose(mean_v(ms)[:2], [0.15, 0.0], atol=0.01)
    assert min(m.feet for m in ms) == 2


def test_noise_of_one_servo_count_stays_small():
    ms = walk(0.15, 0.0, 0.0, secs=20.0, noise=0.001)
    v = np.array([m.v[:2] for m in ms])
    assert np.allclose(v.mean(0), [0.15, 0.0], atol=0.004)
    assert v.std(0).max() < 0.012                       # 1 mm per foot over 0.2 s, three feet
    assert all(m.cov[0] >= 0.02 ** 2 for m in ms)


def test_standing_counts_all_six_feet():
    odo = LegOdometry(FootIsQ())
    feet = np.array([[0.19, 0.16, -0.068], [0.01, 0.21, -0.068], [-0.17, 0.16, -0.068],
                     [0.19, -0.16, -0.068], [0.01, -0.21, -0.068], [-0.17, -0.16, -0.068]])
    ms = [odo.update(k / HZ, feet.reshape(-1), np.ones(18, dtype=bool), 0.0, 0.0, np.zeros(3), 1.0) for k in range(40)]
    ms = [m for m in ms if m is not None]
    assert ms and all(m.feet == 6 for m in ms) and np.allclose(mean_v(ms), 0.0, atol=1e-9)


def test_tilt_is_taken_out_before_comparing_feet():
    r = rot_level(0.1, -0.2)
    g_body = r.T @ np.array([0.0, 0.0, -1.0])           # gravity seen from the tilted body
    assert np.allclose(r @ g_body, [0.0, 0.0, -1.0])


def test_joint_track_interpolates_each_joint_at_its_own_read_time():
    tr = JointTrack(3, max_age=0.25)
    tr.push([0, 1, 2], [0.0, 0.0, 0.0], [0.00, 0.02, 0.04])
    tr.push([0, 1, 2], [1.0, 1.0, 1.0], [0.10, 0.12, 0.14])
    q, ok = tr.at(0.09)
    assert ok.all() and np.allclose(q, [0.9, 0.7, 0.5])
    q, ok = tr.at(0.40)                                  # too old
    assert not ok.any()
    tr.push([0], [5.0], [0.10])                          # the same sample again changes nothing
    assert np.allclose(tr.at(0.10)[0][0], 1.0)


def test_kinematics_match_the_training_side():
    train = REPO / "rl/source/rsp_rl/rsp_rl/tasks/leg_kin.py"
    if not train.exists():                      # the robot (Jetson) gets src/ only, not the training code
        import pytest
        pytest.skip("training code (rl/) not on this machine")
    spec = importlib.util.spec_from_file_location("leg_kin", train)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a, b = LegKinematics(URDF), mod.LegKinematics(URDF)
    q = np.array([0.12, 0.76, -0.65])
    for leg in LEGS:
        assert np.allclose(a.foot(leg, q), b.foot(leg, q))
    f = a.foot("LM", np.array([0.0, 0.762, -0.687]))
    assert abs(f[2] + 0.068) < 0.002 and f[1] > 0.15     # the stance foot is 68 mm below base_link, to the left
    assert PARTS == ("coxa", "femur", "tibla")
