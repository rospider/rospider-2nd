import math
from pathlib import Path

import yaml

from rsp_dashboard.core import (ARM_JOINTS, LEG_JOINTS, ServoTable, clamp_cmd, downsample_scan, load_level,
                                rpy_from_quat, temp_level)

CONFIG = Path(__file__).resolve().parents[2] / "rsp_description" / "config"


def tables():
    return ServoTable([yaml.safe_load(open(CONFIG / f)) for f in ("servos.yaml", "servos_arm.yaml")])


def test_every_leg_and_arm_joint_has_a_servo_with_its_own_id():
    t = tables()
    assert set(LEG_JOINTS + ARM_JOINTS) <= set(t.by_name)
    ids = [t.by_name[n].id for n in LEG_JOINTS + ARM_JOINTS]
    assert sorted(ids) == list(range(1, 24))            # legs 1-18, arm 19-23 (gripper 24 not on the map)


def test_pulse_and_radian_are_inverse_and_follow_direction():
    t = tables()
    for n in ("coxa_LF_joint", "coxa_RF_joint", "joint1"):
        assert math.isclose(t.rad(n, t.pulse(n, 0.3)), 0.3)
        assert t.rad(n, 500) == 0.0
    # 1000 pulses over 240 deg: +100 pulses = 24 deg, sign from direction
    s = t.by_name["coxa_LF_joint"]
    assert math.isclose(t.rad("coxa_LF_joint", 600), s.direction * math.radians(24.0))


def test_each_table_keeps_its_own_scale():
    legs = {"ticks": 1000, "center": 500, "range_deg": 240.0, "joints": {"a": {"id": 1}}}
    other = {"ticks": 4096, "center": 2048, "range_deg": 360.0, "joints": {"b": {"id": 2}}}
    t = ServoTable([legs, other])
    assert math.isclose(t.rad("a", 600), math.radians(24.0))
    assert math.isclose(t.rad("b", 2048 + 1024), math.radians(90.0))


def test_load_prefers_the_simulator_torque_and_saturates():
    assert load_level(err_rad=0.05, torque=1.5, stall=3.0) == 0.5
    assert load_level(err_rad=-0.05) == 0.5
    assert load_level(err_rad=0.5) == 1.0
    assert load_level(torque=-9.0, stall=3.0) == 1.0
    assert load_level() is None


def test_temperature_scale():
    assert temp_level(None) is None
    assert temp_level(25) == 0.0
    assert temp_level(70) == 1.0
    assert 0.4 < temp_level(52) < 0.6                    # the hottest seen holding the low pose (11/05)


def test_scan_keeps_the_nearest_valid_return_per_sector():
    ranges = [1.0, 0.5, float("inf"), 2.0, float("nan"), 0.0, 3.0, 1.5]
    pts = downsample_scan(ranges, 0.0, 0.1, n=4)
    assert pts == [(0.1, 0.5), (0.3, 2.0), (0.7, 1.5)]   # sector 4-5 has no valid return
    assert downsample_scan([], 0.0, 0.1) == []
    assert downsample_scan([float("inf")] * 10, 0.0, 0.1) == []
    assert len(downsample_scan([1.0] * 720, -math.pi, 2 * math.pi / 720, n=180)) == 180


def test_rpy_of_a_yaw_and_of_a_roll():
    h = math.sqrt(0.5)
    r, p, y = rpy_from_quat(0.0, 0.0, h, h)
    assert math.isclose(y, math.pi / 2) and abs(r) < 1e-12 and abs(p) < 1e-12
    r, p, y = rpy_from_quat(math.sin(0.1), 0.0, 0.0, math.cos(0.1))
    assert math.isclose(r, 0.2)


def test_commands_stay_in_the_policy_range_and_nan_becomes_zero():
    assert clamp_cmd(1.0, -1.0, 9.0) == (0.18, -0.08, 0.5)
    assert clamp_cmd(-1.0, 1.0, -9.0) == (-0.10, 0.08, -0.5)
    assert clamp_cmd(float("nan"), float("inf"), 0.1) == (0.0, 0.0, 0.1)


def test_depth_view():
    import numpy as np
    from rsp_dashboard.core import depth_view
    d = np.full((100, 160), 2.0, np.float32)
    d[40:60, 70:90] = 0.5                   # something in the middle, near
    d[:, :10] = 0.0                         # no reading on the left edge
    d[0, 20] = 0.01                         # one bad pixel: not the nearest
    img, s = depth_view(d, 0.25, 3.0)
    assert img.shape == (100, 160, 3)
    assert s["centre_m"] == 0.5 and s["nearest_m"] == 0.5
    assert s["valid_pct"] == 93.8
    assert tuple(img[0, 0]) == (38, 38, 38)                       # no reading: grey
    near, far = img[50, 80].astype(int), img[90, 150].astype(int)
    assert near[2] > near[0] and far[0] > far[2]                    # near reddish, far bluish (BGR)
