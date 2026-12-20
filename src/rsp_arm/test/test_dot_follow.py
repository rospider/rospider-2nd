"""rsp_arm.dot_follow: spot finding, spot in 3D, and the correction loop (12/17)."""
import math

import numpy as np

from rsp_arm.dot_follow import DotCorrector, find_spot, seam_from_dict, seam_to_dict, spot_point, trim
from rsp_arm.gap import seam_axes
from rsp_arm.seam import Seam

K = np.array([[420.0, 0, 320.0], [0, 420.0, 200.0], [0, 0, 1]])


def square_seam():
    """a fillet along +y at x = 0.34, z = 0.09: wall facing -x, plate facing +z (base_link)."""
    n_wall, n_plate = np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])
    bis = (n_wall + n_plate) / math.sqrt(2)
    a, b = np.array([0.34, -0.04, 0.09]), np.array([0.34, 0.04, 0.09])
    return Seam(a, b, np.array([0, 1.0, 0]), (n_wall, n_plate), bis, 90.0, 0.0005, 1000)


def picture_with_spot(u, v, h=400, w=640):
    img = np.full((h, w, 3), 200, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - u, yy - v)
    glow = r < 14
    img[glow] = (60, 230, 60)                          # green glow (bgr or rgb: the same)
    img[r < 3] = (255, 255, 255)                       # saturated core
    return img


def test_find_spot_centre_and_none():
    uv = find_spot(picture_with_spot(401.0, 123.0))
    assert uv is not None and abs(uv[0] - 401) < 1.0 and abs(uv[1] - 123) < 1.0
    assert find_spot(np.full((400, 640, 3), 200, np.uint8)) is None


def test_spot_point_inverts_projection():
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])     # optical z forward = base +x
    T[:3, 3] = [0.15, 0.0, 0.25]
    p = np.array([0.34, 0.02, 0.21])                                  # inside the 640 x 400 picture
    c = T[:3, :3].T @ (p - T[:3, 3])
    uv = (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2])
    depth = np.full((400, 640), c[2], np.float32)
    got = spot_point(uv, depth, K, T)
    assert np.abs(got - p).max() < 1e-6
    assert spot_point(uv, np.zeros((400, 640), np.float32), K, T) is None


def test_correction_converges_on_a_biased_beam():
    """the beam lands 9 mm to one side of where it is aimed (the 12/17 robot: 4-14 mm); the loop takes it out."""
    s = square_seam()
    d, side, bis = seam_axes(s)
    bias = 0.009 * side
    c = DotCorrector(s, gain=0.7, step=0.004)
    target = 0.5 * (s.a + s.b)
    for _ in range(8):
        spot = target + c.offset + bias                # where the beam really goes (its side component)
        c.update(spot)
    assert abs(c.log[-1]["side_mm"]) < 0.5
    assert abs(c.side + 0.009) < 1e-3


def test_correction_holds_without_a_spot_and_respects_limits():
    s = square_seam()
    c = DotCorrector(s, step=0.004, limit=0.006)
    assert c.update(None)["seen"] is False and c.side == 0.0
    far = 0.5 * (s.a + s.b) + 0.05 * seam_axes(s)[1]
    for _ in range(5):
        c.update(far)
    assert abs(c.side) <= 0.006 + 1e-12


def test_trim_and_dict_round_trip():
    s = square_seam()
    t = trim(s, 0.04, center=np.array([0.34, 0.03, 0.09]))
    assert abs(t.length - 0.04) < 1e-9 and t.b[1] <= s.b[1] + 1e-12 and t.a[1] >= s.a[1] - 1e-12
    r = seam_from_dict(seam_to_dict(t))
    assert np.allclose(r.a, t.a) and np.allclose(r.bisector, t.bisector)


def test_far_spot_is_gated_and_seek_steps_toward_the_corner():
    s = square_seam()
    c = DotCorrector(s, gate=0.03, seek_step=0.008)
    far = 0.5 * (s.a + s.b) + 0.05 * seam_axes(s)[1]
    assert c.update(far)["seen"] is False and c.lost == 1 and c.side == 0.0
    rec = c.seek(+1.0)                                  # spot on the face on the +side: move to -side
    assert c.lost == 0 and abs(c.side + 0.008) < 1e-12 and rec["seek"] == 1.0
