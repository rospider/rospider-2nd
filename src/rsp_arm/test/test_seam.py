"""seam.py on ray-cast fillet joints (synth_fillet.py)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_fillet import look_at, render  # noqa: E402

from rsp_arm.seam import SeamParams, add_depth_noise, depth_to_points, detect_fillet, seam_error  # noqa: E402

K = (430.0, 430.0, 319.5, 199.5)      # 640 x 400, about 73 deg across (Aurora 930 colour-aligned depth)


def _detect(eye, target, noise=None, seed=0, **scene):
    T = look_at(eye, target)
    depth, a, b = render(T, K, **scene)
    if noise is not None:
        depth = add_depth_noise(depth, np.random.default_rng(seed), sigma_at=noise)
    seam = detect_fillet(depth_to_points(depth, K), SeamParams(seed=seed))
    return (seam.moved(T) if seam is not None else None), a, b


def _line_error(seam, a, b):
    """Largest distance of the found ends from the true line, and the angle between the lines."""
    v = (b - a) / np.linalg.norm(b - a)
    dist = [np.linalg.norm((p - a) - ((p - a) @ v) * v) for p in (seam.a, seam.b)]
    return max(dist), math.degrees(math.acos(min(1.0, abs(seam.direction @ v))))


def test_clean_fillet_is_found_within_half_a_millimetre():
    seam, a, b = _detect((-0.02, 0.0, 0.30), (0.30, 0.0, 0.0))
    assert seam is not None
    dist, ang = _line_error(seam, a, b)
    assert dist < 0.0005 and ang < 0.3
    assert abs(seam.angle_deg - 90.0) < 0.5
    assert abs(seam.length - 0.20) < 0.008


def test_bisector_points_out_of_the_corner():
    seam, _, _ = _detect((-0.02, 0.0, 0.30), (0.30, 0.0, 0.0))
    want = np.array([-1.0, 0.0, 1.0]) / math.sqrt(2)      # away from the wall and up from the plate
    assert seam.bisector @ want > 0.999


@pytest.mark.parametrize("seed", range(5))
def test_noisy_depth_keeps_the_line_within_two_millimetres(seed):
    seam, a, b = _detect((-0.02, 0.03, 0.30), (0.30, 0.0, 0.0), noise=0.003, seed=seed)
    assert seam is not None
    dist, ang = _line_error(seam, a, b)
    assert dist < 0.002 and ang < 1.5


def test_seam_seen_at_an_angle_and_off_centre():
    seam, a, b = _detect((0.0, 0.12, 0.28), (0.30, -0.02, 0.0), noise=0.003)
    assert seam is not None
    dist, ang = _line_error(seam, a, b)
    assert dist < 0.002 and ang < 1.5


def test_the_plate_is_chosen_not_the_floor_under_it():
    # thick plate: the floor is 20 mm lower and is also a big plane meeting the wall's plane
    seam, a, b = _detect((-0.02, 0.0, 0.32), (0.30, 0.0, 0.0), noise=0.002, t=0.020)
    assert seam is not None
    assert abs(seam.a[2] - 0.020) < 0.002 and abs(seam.b[2] - 0.020) < 0.002


def test_ends_follow_a_short_seam():
    seam, a, b = _detect((-0.02, 0.0, 0.30), (0.30, 0.0, 0.0), y=(-0.04, 0.06))
    lo, hi = sorted([seam.a[1], seam.b[1]])
    assert abs(lo + 0.04) < 0.005 and abs(hi - 0.06) < 0.005


def test_no_wall_gives_no_seam():
    seam, _, _ = _detect((-0.02, 0.0, 0.30), (0.30, 0.0, 0.0), wall_h=0.0)
    assert seam is None


def test_seam_error_axes():
    seam, a, b = _detect((-0.02, 0.0, 0.30), (0.30, 0.0, 0.0))
    p = seam.a + 0.05 * seam.direction + 0.004 * seam.bisector
    e = seam_error(seam, p[None, :])
    assert abs(e["along"][0] - 0.05) < 1e-9 and abs(e["off"][0] - 0.004) < 1e-9 and abs(e["cross"][0]) < 1e-9


def test_outside_corner_of_a_bench_is_not_a_seam():
    # a thick plate without a wall: its top front edge is an OUTSIDE corner of two big faces; the
    # only inside corner in view is where its front face stands on the floor
    seam, _, _ = _detect((-0.05, 0.0, 0.30), (0.20, 0.0, 0.0), t=0.06, wall_h=0.0, plate_x=(0.15, 0.40))
    assert seam is None or max(seam.a[2], seam.b[2]) < 0.01


def test_expected_place_picks_the_plate_seam_not_the_plate_on_the_floor():
    # thick plate: its front face on the floor is an inside corner too
    T = look_at((-0.10, 0.0, 0.34), (0.26, 0.0, 0.0))
    depth, a, b = render(T, K, t=0.05, plate_x=(0.14, 0.36))
    P = depth_to_points(depth, K)
    want = T[:3, :3].T @ (np.array([0.30, 0.0, 0.05]) - T[:3, 3])
    seam = detect_fillet(P, SeamParams(), expected=(want, 0.08)).moved(T)
    assert abs(seam.a[2] - 0.05) < 0.002 and abs(seam.a[0] - 0.30) < 0.002
    floor_corner = T[:3, :3].T @ (np.array([0.14, 0.0, 0.0]) - T[:3, 3])
    other = detect_fillet(P, SeamParams(), expected=(floor_corner, 0.03))
    assert other is None or abs(other.moved(T).a[2]) < 0.003
