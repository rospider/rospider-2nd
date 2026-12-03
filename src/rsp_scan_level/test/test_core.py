import math

import numpy as np
from rsp_scan_level.core import level_scan, rot_rpy

N = 360
A0, INC = -math.pi, 2 * math.pi / N
MOUNT_R, MOUNT_T = np.eye(3), np.array([0.10, 0.0, 0.035])
H = 0.135                                  # body origin above the floor: lidar at 0.17 m


def scan_of_world(roll, pitch, walls=3.0):
    """Ranges a tilted lidar would read in a square room (walls at +-walls from the lidar) with a floor."""
    R = rot_rpy(roll, pitch, 0.0)
    o = R @ MOUNT_T + np.array([0.0, 0.0, H])
    ang = A0 + INC * np.arange(N)
    d = (R @ MOUNT_R @ np.stack([np.cos(ang), np.sin(ang), np.zeros(N)])).T
    with np.errstate(divide="ignore", invalid="ignore"):
        t_wall = np.minimum(np.where(d[:, 0] != 0, (np.sign(d[:, 0]) * walls) / d[:, 0], np.inf),
                            np.where(d[:, 1] != 0, (np.sign(d[:, 1]) * walls) / d[:, 1], np.inf))
        t_floor = np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)
    return np.minimum(t_wall, t_floor), t_floor < t_wall


def test_level_body_changes_nothing():
    r, _ = scan_of_world(0.0, 0.0)
    out = level_scan(r, A0, INC, 0.0, 0.0, MOUNT_R, MOUNT_T, H)
    assert out.n_floor == 0
    assert np.allclose(out.ranges, r, atol=1e-9)


def test_floor_hits_are_dropped_and_walls_kept():
    roll, pitch = math.radians(4.0), math.radians(-3.0)
    r, hit_floor = scan_of_world(roll, pitch)
    assert hit_floor.sum() > 20                       # the case exists: the floor is in the scan
    out = level_scan(r, A0, INC, roll, pitch, MOUNT_R, MOUNT_T, H)
    assert out.n_floor >= hit_floor.sum()             # every floor hit is dropped (a few low wall hits too)
    assert out.n_floor <= hit_floor.sum() + 30     # wall hits under floor_clear go too
    level, _ = scan_of_world(0.0, 0.0)
    kept = np.isfinite(out.ranges)
    assert kept.sum() > 0.5 * N
    assert np.abs(out.ranges[kept] - level[kept]).max() < 0.03   # walls where a level lidar sees them


def test_whole_scan_rule_would_keep_this_scan():
    # 2 deg of roll: under the old 5 deg rule the scan passes with the floor in it
    roll = math.radians(2.0)
    r, hit_floor = scan_of_world(roll, 0.0, walls=6.0)
    assert hit_floor.any()
    out = level_scan(r, A0, INC, roll, 0.0, MOUNT_R, MOUNT_T, H)
    kept = np.isfinite(out.ranges)
    level, _ = scan_of_world(0.0, 0.0, walls=6.0)
    assert np.abs(out.ranges[kept] - level[kept]).max() < 0.03


def test_tilt_per_beam():
    # the body rolls from +6 to -6 deg during the turn; one value for the whole scan is wrong
    roll = np.radians(np.linspace(6.0, -6.0, N))
    r = np.empty(N)
    for i in range(N):
        r[i] = scan_of_world(float(roll[i]), 0.0, walls=6.0)[0][i]
    out = level_scan(r, A0, INC, roll, 0.0, MOUNT_R, MOUNT_T, H)
    level, _ = scan_of_world(0.0, 0.0, walls=6.0)
    kept = np.isfinite(out.ranges)
    assert np.abs(out.ranges[kept] - level[kept]).max() < 0.03
    one = level_scan(r, A0, INC, 0.0, 0.0, MOUNT_R, MOUNT_T, H)        # no correction: floor kept as wall
    assert np.abs(one.ranges - level).max() > 0.5


def test_invalid_ranges_ignored():
    r, _ = scan_of_world(0.0, 0.0)
    r[:10] = np.inf
    r[10:20] = 0.0
    out = level_scan(r, A0, INC, 0.0, 0.0, MOUNT_R, MOUNT_T, H)
    assert out.n_in == N - 20
    assert not np.isfinite(out.ranges[:20]).any()


def test_yaw_deskew_turns_beams_to_the_reference_heading():
    # a wall point straight ahead at 2 m, seen by a beam taken when the body was 0.1 rad further left
    # than at the reference time: in the reference heading the point is 0.1 rad to the left
    n = 360
    inc = 2 * math.pi / n
    r = np.full(n, np.inf)
    r[0] = 2.0
    out = level_scan(r, 0.0, inc, 0.0, 0.0, np.eye(3), np.zeros(3), 0.1, yaw=np.full(n, 0.1))
    k = int(np.argmin(out.ranges))
    assert abs(k * inc - 0.1) < inc and abs(out.ranges[k] - 2.0) < 1e-6
