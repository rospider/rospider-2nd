"""weld_follow.py with a fake robot: a square fillet, an arm whose joint2 sags (the 12/17 robot: 6-9 pulses short
under load), a camera that sees where the beam really lands. The spot correction has to put it on the seam.

    PYTHONPATH=src/rsp_arm python3 -m pytest -q tools/jetson/test/test_weld_follow.py
"""
import io
import json
import math
import os
import sys
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "rsp_arm"))
sys.path.insert(0, os.path.join(HERE, ".."))

import weld_follow as wf                                    # noqa: E402
from rsp_arm.gap import pose, seam_axes                     # noqa: E402
from rsp_arm.kinematics import Arm                          # noqa: E402
from rsp_arm.seam import Seam                               # noqa: E402
from rsp_arm.weld import tool_axis                          # noqa: E402

URDF = os.path.join(ROOT, "src", "rsp_description", "urdf", "rospider_laser_v18.urdf")
SERVOS = os.path.join(ROOT, "src", "rsp_description", "config", "servos_arm.yaml")
K = np.array([[418.26, 0, 326.03], [0, 419.13, 189.92], [0, 0, 1]])


def jig():
    """the 12/17 jig, measured: wall at x 0.345 facing the robot, plate top at z 0.088, seam along y."""
    n_wall, n_plate = np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])
    bis = (n_wall + n_plate) / math.sqrt(2)
    return Seam(np.array([0.345, 0.0, 0.088]), np.array([0.345, 0.10, 0.088]), np.array([0, 1.0, 0]),
                (n_wall, n_plate), bis, 90.0, 0.0005, 1500)


def jig_depth(seam, T):
    """depth picture [m] of the jig (wall and plate, 0.2 m wide along the seam) from the camera pose T."""
    yy, xx = np.mgrid[0:400, 0:640]
    ray = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx, float)], -1)
    o, D = T[:3, 3], ray @ T[:3, :3].T                       # base frame; the ray's camera z is 1, so t is depth
    dep = np.full((400, 640), np.inf)
    d = seam.direction
    for n, other in ((seam.normals[0], seam.normals[1]), (seam.normals[1], seam.normals[0])):
        den = D @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (n @ (seam.a - o)) / den
        p = o + t[..., None] * D
        al = (p - seam.a) @ d
        ok = (den < 0) & (t > 0) & ((p - seam.a) @ other >= 0) & (al > -0.05) & (al < 0.15)
        dep = np.where(ok & (t < dep), t, dep)
    dep[380:] = np.inf                                       # 12/17: no depth in the bottom rows
    return np.where(np.isfinite(dep), dep, np.nan).astype(np.float32)


class FakeIO:
    def __init__(self, seam, sag, dist, measured=True):
        self.seam, self.sag_true, self.dist, self.measured = seam, np.asarray(sag, float), dist, measured
        self.hits = []                                       # (t, true side of the spot from the seam [m])
        self.arm = wf.laser_arm(URDF, dist, SERVOS, (0.0134, 0.0099))     # the real beam: shifted as measured 12/17
        self.cam = Arm(URDF, tip="depth_cam_frame")
        self.servos = wf.Servos(SERVOS)
        self.q_cmd, self.sag = None, np.zeros(5)
        self.laser, self.K_rgb, self.K_depth = False, K, K
        self.t = 0.0
        self.rgb = self.depth = (0.0, None)

    def ready(self):
        return ["hw"]

    def spin(self, s):
        self.t += s

    def send(self, pulses, dur, q=None):
        if 24 in pulses:
            self.laser = pulses[24] < 40
        if q is not None:
            self.q_cmd = np.asarray(q, float)
            self.sag = self.sag_true.copy() if self.measured else np.zeros(5)   # the driver's reads (or not)
        self.t += dur
        self.rgb = self.depth = (self.t, None)
        self._render()

    def _render(self):
        img = np.full((400, 640, 3), 190, np.uint8)
        dep = np.full((400, 640), np.nan, np.float32)
        if self.q_cmd is not None:
            q = self.q_cmd + self.sag_true                 # where the arm really is
            dep = jig_depth(self.seam, pose(self.cam, q[:self.cam.n]))
        if self.laser and self.q_cmd is not None:
            ax = tool_axis(self.arm, q)
            o = self.arm.fk(q)[0] - self.dist * ax          # the laser's exit
            hit = None
            for n in self.seam.normals:                     # the nearest face the beam meets, in front of the other
                den = n @ ax
                if den >= 0:
                    continue
                t = n @ (self.seam.a - o) / den
                p = o + t * ax
                other = [m for m in self.seam.normals if m is not n][0]
                if t > 0 and other @ (p - self.seam.a) >= -1e-6 and (hit is None or t < hit[0]):
                    hit = (t, p)
            if hit is not None:
                T = pose(self.cam, q[:self.cam.n])
                c = T[:3, :3].T @ (hit[1] - T[:3, 3])
                u, v = K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]
                yy, xx = np.mgrid[0:400, 0:640]
                r = np.hypot(xx - u, yy - v)
                img[r < 12] = (60, 230, 60)
                img[r < 3] = (255, 255, 255)
                self.hits.append((self.t, float((hit[1] - self.seam.a) @ seam_axes(self.seam)[1])))
        self.rgb, self.depth = (self.t, img), (self.t, dep)

    def frame(self, after, timeout=3.0):
        self.t += 0.07
        self._render()
        return self.rgb[1], self.depth[1]

    def cam_q(self, q):
        return np.asarray(q, float) + self.sag

    def temps(self, ids=(19, 20, 21, 22)):
        return {i: 40 for i in ids}


def run(sag, dist=0.10, extra=(), measured=True):
    seam = jig()
    fake = FakeIO(seam, sag, dist, measured)
    wf.RosIO = lambda: fake
    wf.detect = lambda *a, **k: (seam, [])
    sys.argv = ["weld_follow.py", "--urdf", URDF, "--servos", SERVOS, "--dist", str(dist),
                "--expected", "0.345,0.05,0.088", "--max_len", "0.06", "--save", "",
                "--sag2_moving_deg", "0",                         # the real robot's moving sag, not this fake's
                *(() if "THREAD" in os.environ else ("--sync_looks",)), *extra]
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = wf.main()
    return rc, [json.loads(line) for line in buf.getvalue().splitlines() if line.startswith("{")], fake


def test_aim_and_pass_take_out_a_joint2_sag():
    rc, lines, fake = run([0.0, 0.03, 0.0, 0.0, 0.0], extra=("--sag_ff", "0"))   # joint2 ~7 pulses back
    steps = [ln["step"] for ln in lines]
    assert rc == 0, lines[-3:]
    aims = [ln for ln in lines if ln["step"] == "aim"]
    assert aims[0]["seen"] and abs(aims[0]["side_mm"]) > 3.0              # the sag shows at the start
    passes = [ln for ln in lines if ln["step"] == "pass" and ln["seen"]]
    assert passes and max(abs(p["side_mm"]) for p in passes[len(passes) // 2:]) < 1.5
    assert "done" in steps and fake.laser is False
    assert all(ln["how"] in ("beam", "camera") for ln in aims + passes)   # the seam was found in every look


def test_sag_feed_forward_aims_before_the_first_look():
    """--sag_ff (default): joint2's measured sag is put into the command before any look, so the first aim is
    already closer than without it, and the pass ends on the seam the same."""
    _, off, _ = run([0.0, 0.03, 0.0, 0.0, 0.0], extra=("--sag_ff", "0"))
    rc, on, fake = run([0.0, 0.03, 0.0, 0.0, 0.0])
    assert rc == 0, on[-3:]
    first = lambda L: abs([ln for ln in L if ln["step"] == "aim"][0]["side_mm"])      # noqa: E731
    assert first(on) < 0.6 * first(off)
    passes = [ln for ln in on if ln["step"] == "pass" and ln["seen"]]
    assert passes and max(abs(p["side_mm"]) for p in passes[len(passes) // 2:]) < 1.5
    assert all("ff_mm" in p and "need_mm" in p for p in passes)


def test_lsq_with_sag_feed_forward_follows_a_step_the_line_cannot():
    """12/20 runs 9, 10: the needed correction stepped by 8~10 mm right of the middle where joint2's sag went from
    -4 to 0 deg. Here: need = 3 mm - 0.87 * shift, the shift -18 mm, then 0 over 6 cm. With the shift fed, the
    command stays within 1 mm of the need after the start; the line alone is off by several mm at the step."""
    seam = jig()
    d = seam_axes(seam)[0]
    a = np.arange(0.0, 0.40, 0.002)
    shift = np.interp(a, [0.0, 0.22, 0.28, 0.40], [-0.018, -0.018, 0.0, 0.0])
    need = 0.003 - 0.87 * shift
    errs = {}
    for ff in (0.0, 0.87):
        c = wf.LsqCorrector(seam, sag_ff=ff, limit=0.1, gate=0.15)
        cmd = []
        for k in range(len(a)):
            c.feed(shift[max(k - 1, 0)])
            c.offset_at(seam.a + d * a[k])
            cmd.append(c.total)
            j = k - 1                                               # the look of the row before arrives now
            if j >= 0:
                c.applied, c.shift = cmd[j], shift[j]
                c.update(seam.a + d * a[j] + seam_axes(seam)[1] * (cmd[j] - need[j]))
        errs[ff] = np.abs(np.array(cmd) - need)[a > 0.03]
    assert errs[0.87].max() < 0.001
    assert errs[0.0].max() > 0.004


def test_lsq_local_bias_moves_smoothly_with_gain():
    """12/21 run 19: the bias went -3.6 -> 0 -> -3 mm a look round its 2 mm switch. With local_gain 0.3 and no
    switch, looks whose distance from the line wanders round 2 mm move the bias by at most 0.3 of that a look; the
    old setting jumps by the whole median."""
    seam = jig()
    d, s_ax = seam_axes(seam)[:2]
    rng = np.random.default_rng(0)
    a = np.arange(0.0, 0.40, 0.004)
    block = (np.arange(len(a)) // 3) % 2                            # 3 looks at +2.6 mm, 3 at +1.4 mm, ...
    need = 0.003 + np.where(a > 0.30, np.where(block == 0, 0.0026, 0.0014), 0.0) + 0.0002 * rng.standard_normal(len(a))
    jumps = {}
    for gain, lmin in ((1.0, 0.002), (0.3, 0.0)):
        c = wf.LsqCorrector(seam, limit=0.1, gate=0.15, local_n=4, local_min=lmin, local_gain=gain)
        b = []
        for k in range(len(a)):
            c.applied = 0.0
            c.update(seam.a + d * a[k] + s_ax * (0.0 - need[k]))
            b.append(c.bias)
        jumps[gain] = np.abs(np.diff(b)).max()
    assert jumps[0.3] < 0.4 * jumps[1.0]
    assert jumps[0.3] < 0.0012


def test_unmeasured_sag_is_seen_in_the_same_picture():
    """The driver's reads do not show the sag (12/17: each arm servo is read about once a second, mid-move reads
    are thrown away). Through FK the spot would look on the seam; in the same picture it does not."""
    rc, lines, fake = run([0.0, 0.03, 0.0, 0.0, 0.0], measured=False)
    assert rc == 0, lines[-3:]
    aims = [ln for ln in lines if ln["step"] == "aim"]
    assert aims[0]["seen"] and abs(aims[0]["side_mm"]) > 3.0
    assert abs(aims[0]["seam_shift_side_mm"]) > 3.0 or abs(aims[0]["seam_shift_out_mm"]) > 3.0   # the arm error shows
    late = [s for t, s in fake.hits[len(fake.hits) // 2:]]
    assert late and max(abs(s) for s in late) < 0.0015                    # where the beam really lands


def test_no_spot_stops_and_switches_the_laser_off():
    rc, lines, fake = run([0.0, 0.03, 0.0, 0.0, 0.0], extra=["--laser_on", "50", "--need_spot"])   # "on" never lights it
    assert rc == 1 and lines[-1]["step"] == "error" and "not seen" in lines[-1]["why"]
    assert fake.laser is False
