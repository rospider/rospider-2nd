import math

import numpy as np
import pytest

from rsp_sensors import core


def Rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def Rx(a):
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = core.quat_to_R(*q)
        assert np.allclose(core.quat_to_R(*core.R_to_quat(R)), R, atol=1e-9)
    with pytest.raises(ValueError):
        core.quat_to_R(0, 0, 0, 0)


def test_imu_to_base_with_the_vendor_mount():
    # vendor URDF: base <- imu is a yaw of -90 deg, so base x = imu y and base y = -imu x
    R = Rz(-math.pi / 2)
    gyro, accel, _ = core.imu_to_base(R, [1.0, 2.0, 3.0], [0.0, 0.0, 9.8], None)
    assert np.allclose(gyro, [2.0, -1.0, 3.0])
    assert np.allclose(accel, [0.0, 0.0, 9.8])
    # body rolled 10 deg about its own x: the IMU reports the orientation of its own frame
    R_world_base = Rx(math.radians(10))
    _, _, out = core.imu_to_base(R, [0, 0, 0], [0, 0, 0], R_world_base @ R)
    assert np.allclose(out, R_world_base)
    roll, pitch = core.roll_pitch(out)
    assert math.isclose(math.degrees(roll), 10, abs_tol=1e-6) and abs(pitch) < 1e-9


def test_imu_calibration_identity_and_values():
    g, a = core.ImuCalib().apply([1, 2, 3], [4, 5, 6])
    assert np.allclose(g, [1, 2, 3]) and np.allclose(a, [4, 5, 6])
    c = core.ImuCalib.from_values([0.1, 0, 0], [2, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 1])
    g, a = c.apply([1, 2, 3], [4, 5, 6])
    assert np.allclose(g, [0.9, 2, 3]) and np.allclose(a, [8, 5, 5])


def test_static_calibration_recovers_bias_noise_and_gravity():
    rng = np.random.default_rng(1)
    n, bias, tilt = 5000, np.array([0.01, -0.02, 0.005]), math.radians(3)
    gyro = bias + rng.normal(0, 0.002, (n, 3))
    accel = Rx(tilt).T @ np.array([0, 0, 9.7]) + rng.normal(0, 0.03, (n, 3))
    r = core.imu_static_calibration(gyro, accel, 9.80665)
    assert np.allclose(r["gyro_bias"], bias, atol=2e-4)
    assert np.allclose(r["gyro_std"], 0.002, rtol=0.1) and np.allclose(r["accel_std"], 0.03, rtol=0.1)
    assert math.isclose(r["accel_scale"], 9.80665 / 9.7, rel_tol=1e-3)
    assert math.isclose(r["tilt_from_sensor_z_deg"], 3, abs_tol=0.05)


def test_rate_stats_and_levels():
    s = core.RateStats()
    for i in range(100):
        s.add(i * 0.02, i * 0.02 - 0.005)
    r = s.summary(now=99 * 0.02 + 0.01)
    assert math.isclose(r["hz"], 50, rel_tol=1e-6) and math.isclose(r["age_mean"], 0.005, rel_tol=1e-6)
    assert core.stream_level(r, 50, 0.2, 1.0)[0] == 0
    assert core.stream_level(r, 100, 0.2, 1.0)[0] == 1
    assert core.stream_level(s.summary(now=10.0), 50, 0.2, 1.0)[0] == 3
    assert core.stream_level(core.RateStats().summary(0.0), 50, 0.2, 1.0)[0] == 3


def test_joint_velocity():
    v = core.JointVelocity()
    assert np.allclose(v.update(0.0, [0.0, 1.0]), 0)
    assert np.allclose(v.update(0.1, [0.1, 0.8]), [1.0, -2.0])
    f = core.JointVelocity(lowpass_hz=1.0)
    f.update(0.0, [0.0])
    assert 0 < f.update(0.01, [0.01])[0] < 1.0       # filtered: below the raw 1 rad/s


def test_battery_fraction():
    assert core.battery_fraction(12.6, 9.9, 12.6) == 1.0
    assert core.battery_fraction(9.0, 9.9, 12.6) == 0.0
    assert math.isclose(core.battery_fraction(11.25, 9.9, 12.6), 0.5)


def test_scan_statistics():
    rng = np.random.default_rng(2)
    r = 2.0 + rng.normal(0, 0.01, (200, 360))
    r[:, :90] = np.inf                      # a cropped sector
    r[:, 100] = 0.5 + rng.normal(0, 0.01, 200)
    s = core.scan_statistics(r, 0.02, 12.0)
    assert s["steady_beams"] == 270 and math.isclose(s["valid_share"], 0.75)
    assert math.isclose(s["range_std_median"], 0.01, rel_tol=0.1) and s["nearest_beam"] == 100


def test_depth_statistics_and_fov():
    rng = np.random.default_rng(3)
    d = 1.0 + rng.normal(0, 0.002, (30, 40, 64)).astype(np.float32)
    d[:, :10] = 0
    s = core.depth_statistics(d, patch=10)
    assert math.isclose(s["valid_share"], 0.75) and math.isclose(s["centre_std"], 0.002, rel_tol=0.2)
    h, v = core.fov_deg(640, 400, 320 / math.tan(math.radians(35.5)), 200 / math.tan(math.radians(24)))
    assert math.isclose(h, 71, abs_tol=1e-6) and math.isclose(v, 48, abs_tol=1e-6)
