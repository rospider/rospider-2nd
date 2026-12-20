"""Core checks without ROS or Isaac: run with  python3 -m pytest src/rsp_policy_runner/test"""
import json
import math
import pathlib
import sys

import pytest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rsp_policy_runner.core import Contract, ObsBuilder, Safety, TripodPrior  # noqa: E402
from rsp_policy_runner.perception import FrontScan, HeadingHold, centerline_wz, yaw_of  # noqa: E402

LEGS = ["LF", "LM", "LR", "RF", "RM", "RR"]
NAMES = [f"{p}_{l}_joint" for p in ("coxa", "femur", "tibla") for l in LEGS]
PRIOR = {"freq_hz": 1.0, "lift_femur": 0.5, "lift_tibia": 0.3, "swing_per_mps": 2.0, "swing_max": 0.4,
         "turn_half_width": 0.25, "move_threshold": 0.03}


def contract(tmp_path, front=False):
    terms = [{"name": n, "dim": [d * 5], "scale": s, "clip": None, "history_length": 5}
             for n, d, s in (("base_ang_vel", 3, None), ("projected_gravity", 3, None), ("velocity_commands", 3, None),
                             ("joint_pos", 18, None), ("joint_vel", 18, 0.05), ("actions", 18, None), ("gait_phase", 2, None))]
    if front:
        terms.append({"name": "front_scan", "dim": [81 * 5], "scale": None, "clip": None, "history_length": 5})
    d = {"joint_names": NAMES, "default_joint_pos": {n: 0.1 for n in NAMES}, "action": {"scale": 0.5},
         "prior": PRIOR, "observation": {"history_length": 5, "terms": terms},
         "obs_dim": sum(t["dim"][0] for t in terms), "policy_rate_hz": 50}
    p = tmp_path / "policy.json"
    p.write_text(json.dumps(d))
    return Contract.load(p)


def test_obs_layout_and_history(tmp_path):
    c = contract(tmp_path)
    assert c.obs_dim == 325
    ob = ObsBuilder(c)
    vals = {n: np.zeros(3) for n in ("base_ang_vel", "projected_gravity", "velocity_commands")}
    vals.update({n: np.zeros(18) for n in ("joint_pos", "joint_vel", "actions")}, gait_phase=np.zeros(2))
    vals["base_ang_vel"] = np.array([1.0, 2.0, 3.0])
    o1 = ob.build(vals)
    assert np.allclose(o1[:15], np.tile([1, 2, 3], 5))          # history filled with the first value
    vals["base_ang_vel"] = np.array([4.0, 5.0, 6.0])
    o2 = ob.build(vals)
    assert np.allclose(o2[:15], [1, 2, 3] * 4 + [4, 5, 6])       # oldest first
    vals["joint_vel"] = np.full(18, 10.0)
    o3 = ob.build(vals)
    start = 15 * 3 + 90
    assert np.allclose(o3[start + 90 - 18:start + 90], 0.5)      # scale 0.05 applied


def test_prior_tripod_and_direction():
    pr = TripodPrior(NAMES, PRIOR)
    out = [pr.step(0.02, np.array([0.15, 0.0, 0.0])) for _ in range(50)]   # one 1 Hz cycle
    out = np.array(out)
    fem = {l: out[:, NAMES.index(f"femur_{l}_joint")] for l in LEGS}
    # tripods lift in opposite halves
    assert np.corrcoef(fem["LF"], fem["RM"])[0, 1] > 0.99 and np.corrcoef(fem["LF"], fem["RF"])[0, 1] < -0.3
    # while LF is lifted its coxa moves toward the front (left: negative = forward)
    cox = out[:, NAMES.index("coxa_LF_joint")]
    up = fem["LF"] > 0.1
    assert np.mean(np.diff(cox)[up[1:]]) < 0
    # no command: no motion, phase frozen
    ph = pr.phase
    assert np.allclose(pr.step(0.02, np.zeros(3)), 0.0) and pr.phase == ph


def test_safety_rate_limit():
    s = Safety(np.full(2, -1.0), np.full(2, 1.0), max_step=0.1)
    s.apply(np.zeros(2), 0.02)
    assert np.allclose(s.apply(np.array([5.0, -5.0]), 0.02), [0.1, -0.1])


def test_front_scan_step():
    xs = np.arange(0.10, 0.51, 0.05)
    ys = np.arange(-0.20, 0.21, 0.05)
    xy = np.array([(x, y) for y in ys for x in xs])
    fs = FrontScan(xy, 0.05, 0.077)
    # flat floor 0.077 below base, a 56 mm step starting at x = 0.30
    pts = []
    for x in np.arange(0.08, 0.53, 0.01):
        for y in np.arange(-0.22, 0.23, 0.01):
            pts.append((x, y, -0.077 + (0.056 if x >= 0.30 else 0.0)))
    v = fs.update(np.array(pts), 0.0, 0.0, 0.0)
    near = v[np.isclose(xy[:, 0], 0.15)]
    far = v[np.isclose(xy[:, 0], 0.45)]
    assert np.allclose(near, 0.0, atol=1e-6) and np.allclose(far, -0.056, atol=1e-6) and fs.unseen == 0.0


def test_centerline():
    assert centerline_wz(0.0, 0.0, None) == 0.0
    assert centerline_wz(0.0, 0.0, 0.1) < 0          # left of the line: turn right
    assert abs(centerline_wz(0.0, 0.0, 10.0)) <= 0.35 + 1e-9


def test_heading_hold():
    h = HeadingHold(k=1.0, wz_max=0.3)
    fwd = np.array([0.15, 0.0, 0.0])
    assert yaw_of((0.0, 0.0, math.sin(0.25), math.cos(0.25))) == pytest.approx(0.5)
    assert h.step(fwd, 0.2)[2] == 0.0                  # the heading at the start is kept
    assert h.step(fwd, 0.25)[2] == pytest.approx(-0.05)  # turned left: turn right
    assert h.step(np.array([0.22, 0.0, 0.0]), 0.25)[2] == pytest.approx(-0.05)  # new speed, same heading
    assert h.step(fwd, 1.5)[2] == pytest.approx(-0.3)   # capped
    assert h.step(fwd, 0.2 - 3.0)[2] == pytest.approx(0.3)  # across +-pi: the short way
    turn = np.array([0.15, 0.0, 0.2])
    assert np.array_equal(h.step(turn, 0.9), turn) and h.ref is None   # a turn command lets go
    assert h.step(fwd, 0.9)[2] == 0.0                  # and the next straight command takes a new heading
    assert np.array_equal(h.step(np.zeros(3), 1.0), np.zeros(3)) and h.ref is None   # stop lets go
    assert np.array_equal(h.step(fwd, None), fwd)       # no orientation: no hold
    out = h.step(fwd, 0.0)
    assert out is not fwd and fwd[2] == 0.0             # the caller's command is not changed


REPO = pathlib.Path(__file__).resolve().parents[3]


def _servo_map():
    from rsp_policy_runner.servo_map import ServoMap
    return ServoMap.load(REPO / "src/rsp_description/config/servos.yaml")


def test_servo_map_roundtrip_and_official_stance():
    sm = _servo_map()
    assert len(sm.names) == 18 and sorted(sm.servo_id(j) for j in sm.names) == list(range(1, 19))
    for j in sm.names:
        for a in (-0.5, 0.0, 0.3):
            assert abs(sm.pulse_to_rad(j, sm.rad_to_pulse(j, a)) - a) <= sm.rad_per_tick
    # official standing pose (action group 01, docs/jetson/JETSON_SETUP.md) has the stance signs
    pose01 = {3: 305, 4: 693, 5: 441, 6: 561, 18: 437}
    a = sm.angles_from_pulses(pose01)
    assert a["femur_LF_joint"] > 0.5 and a["femur_RF_joint"] > 0.5
    assert a["coxa_LF_joint"] > 0 and a["coxa_RF_joint"] < 0 and a["coxa_RR_joint"] > 0


def test_servo_zero_offsets():
    """A servo that reads 12 pulses high in a known pose gets offset 12, and with it the same
    pulses give the known angles again."""
    sm = _servo_map()
    angles = {"femur_LF_joint": 0.7, "coxa_RF_joint": -0.1}
    pulses = {sm.servo_id(j): sm.rad_to_pulse(j, a) + 12 for j, a in angles.items()}
    off = sm.offsets_from_pose(pulses, angles)
    assert all(abs(v - 12) <= 0.5 for v in off.values())
    for j, v in off.items():
        sm.joints[j]["offset"] = v
        assert abs(sm.pulse_to_rad(j, pulses[sm.servo_id(j)]) - angles[j]) <= sm.rad_per_tick


def test_joint_limits_from_urdf():
    from rsp_policy_runner.core import urdf_joint_limits
    names = ["coxa_LF_joint", "coxa_RF_joint", "femur_LM_joint", "tibla_RR_joint"]
    lo, hi = urdf_joint_limits(REPO / "src/rsp_description/urdf/rospider_walk.urdf", names, 0.95)
    assert np.allclose(lo, [-0.9375, -1.4375, -1.6625, -1.671875]) and np.allclose(hi, [1.4375, 0.9375, 1.6625, 1.296875])
    with pytest.raises(KeyError):
        urdf_joint_limits(REPO / "src/rsp_description/urdf/rospider_walk.urdf", ["no_such_joint"], 0.95)


def test_front_scan_from_synthetic_depth():
    """Camera 0.30 m above the ground looking 47 deg down (an arm pose from tools/camera_coverage.py),
    floor and a 56 mm step from x = 0.40 m; grid as v3V2 (x0 0.42). Depth image -> points -> map."""
    from rsp_policy_runner.perception import depth_to_points
    th = math.radians(47.0)
    zc = np.array([math.cos(th), 0.0, -math.sin(th)])
    xc = np.array([0.0, -1.0, 0.0])
    R = np.stack([xc, np.cross(zc, xc), zc], axis=1)        # optical -> base (columns x, y, z)
    c = np.array([0.09, 0.0, 0.22])
    W, H, fx = 160, 120, 120.0
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack(((u - W / 2) / fx, (v - H / 2) / fx, np.ones_like(u, dtype=float)), axis=-1) @ R.T
    depth = np.full((H, W), np.nan)
    for h, cond in ((-0.077 + 0.056, lambda x: x >= 0.40), (-0.077, lambda x: x < 0.40)):
        s = (h - c[2]) / rays[..., 2]
        x = c[0] + s * rays[..., 0]
        ok = (s > 0) & cond(x) & np.isnan(depth)
        depth[ok] = s[ok]                                     # optical z = s (ray z component 1)
    pts = depth_to_points(depth, fx, fx, W / 2, H / 2, stride=1, z_max=2.0) @ R.T + c
    xs, ys = np.linspace(0.22, 0.62, 9), np.linspace(-0.20, 0.20, 9)
    xy = np.array([(x, y) for y in ys for x in xs])
    fs = FrontScan(xy, 0.05, 0.077)
    val = fs.update(pts, 0.0, 0.0, 0.0)
    seen = np.isfinite(fs.seen_t) & (fs.seen_t == 0.0)
    near = seen & (xy[:, 0] < 0.38)
    far = seen & (xy[:, 0] > 0.41)
    assert near.sum() > 10 and far.sum() > 10
    assert np.allclose(val[near], 0.0, atol=2e-3) and np.allclose(val[far], -0.056, atol=2e-3)


def test_servo_step_limit_follows_policy_rate():
    """The step limit must not cut the tripod prior at any policy rate (18 Hz: femur peak
    0.5 * 2 pi rad/s = 41 pulses per tick; the old fixed 30 cut it)."""
    sm = _servo_map()
    for hz in (50.0, 18.181818):
        assert sm.max_pulse_step(hz) > 0.5 * 2 * math.pi / hz / sm.rad_per_tick
    assert sm.max_pulse_step(50.0) == 28 and sm.max_pulse_step(18.181818) == 77


def test_servo_start_from_current_pose():
    """The first pulses are the pose the robot is in, the target is reached over the start
    ticks, no message moves a servo more than the step, and nothing leaves before the pose is
    known. Without the start blend the first target went out as it was (300 pulses in one tick)."""
    from rsp_policy_runner.servo_map import PulseGuard
    cur, tgt = np.array([500.0, 200.0, 700.0]), np.array([800.0, 210.0, 700.0])
    g = PulseGuard(step=77, start_ticks=37)                    # 2 s at 18.18 Hz
    assert g.apply(tgt) is None and g.apply(tgt, np.array([500.0, np.nan, 700.0])) is None
    assert g.apply(np.array([800.0, np.nan, 700.0]), cur) is None      # first target incomplete
    out = [g.apply(tgt, cur) for _ in range(40)]
    moves = np.abs(np.diff(np.vstack([cur] + out), axis=0))
    assert np.all(np.abs(out[0] - cur) <= 9) and moves.max() <= 9      # 300 pulses / 37 ticks
    assert np.array_equal(out[36], tgt) and np.array_equal(out[-1], tgt)
    # after the start: the step limit, and a missing joint keeps its pulse
    assert np.array_equal(g.apply(np.array([400.0, np.nan, 700.0])), [723.0, 210.0, 700.0])
    # a target that moves during the start is joined without a jump
    g = PulseGuard(step=77, start_ticks=10)
    out = [g.apply(np.array([600.0 + 40 * np.sin(i)]), np.array([300.0])) for i in range(12)]
    assert np.abs(np.diff(np.concatenate([[300.0], np.ravel(out)]))).max() <= 77
    assert out[10][0] == round(600.0 + 40 * np.sin(10))
    # start_ticks 0: the old behaviour, no pose needed
    assert np.array_equal(PulseGuard(step=77).apply(tgt), tgt)
