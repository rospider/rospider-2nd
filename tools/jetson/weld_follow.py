#!/usr/bin/env python3
"""Laser seam following on the real robot: depth seam -> pass plan -> aim the spot -> pass with spot correction.
docs/design/final-plan.md 8.30 (12/17). **Moves the arm and switches the laser: only on the user's go-ahead.**

Runs inside the `rsp` container in drive mode (docker/jetson/run.sh drive; legs standing), started by
tools/jetson/weld_follow.sh, which copies this file, src/rsp_arm and the URDF in so the image needs no rebuild.

  1. view   arm to the view pose (--view pulses; default: the pose that saw the jig on 12/17, camera ~0.2 m
            from the seam: the depth there is good, 0.5 mm plane RMS) and wait
  2. detect fillet seam from depth (rsp_arm.seam.detect_fillet, two planes), near --expected; two frames must agree
  3. plan   rsp_arm.weld.plan_weld with the laser tool: the spot --dist past the exit, out of the corner along the
            bisector; the seam is cut to --max_len
  4. aim    move to the pass start, laser on, then up to --aim_iters looks: spot in the colour picture, its depth,
            and the seam found again in that same depth picture (dot_follow.look: no arm angles in the
            comparison), seam_gap -> move the target across the seam until |side| < --aim_tol
  5. pass   the pass at --speed; every --look_every rows the spot is measured and the correction updated
  6. back   laser off, retract, back to the view pose
--plan_only stops after 3 (nothing moves; the arm must already be at --view). --replay npz (PC): 2-3 from a
saved frame (tools/jetson/frame_grab.py output) with no ROS at all.

12/20 from choi (rospider-rl ff9bce4, rl/deploy/weld_yolo_tag): --tags finds the seam from two AprilTags on the jig
wall instead of the depth corner (tag pose from its corners + the arm's camera pose, rise_mm straight down = a seam
point, the line through the two = the seam; module tools/jetson/tag/rsp_tag, a copy of theirs); --track lsq (default)
fits one straight line to all looks (least squares, outliers dropped, rate limited) instead of DotCorrector;
--trt runs YOLO with TensorRT when this runs on the Jetson host; SIGTERM/SIGHUP act as Ctrl+C.

Every step is one JSON line on stdout. Ctrl+C: laser off, the arm holds where it is.
Seam view (12/20): while this runs, the TensorRT seam viewer (tools/jetson/seam_view.py, on the Jetson host at
--seam_url) is switched on, so the dashboard's arm camera shows the detected seam; off at the end (it also goes
off by itself 10 s after the last keep-alive if this is killed). No viewer there: nothing happens.
Guards: arm servo temperatures are read before the aim and after the pass (stop above --temp_max); the laser
is switched off in every exit path; nothing goes out before our board driver subscribes to /servo_controller
(12/17: a rosbag recorder subscribed first and the first command was lost).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from rsp_arm.dot_follow import DotCorrector, beam_gap, find_spot, find_spots, look, seam_to_dict, trim, yolo_gap
from rsp_arm.gap import beam_in_camera, pose as T_of
from rsp_arm.kinematics import Arm
from rsp_arm.seam import SeamParams, depth_to_points, detect_fillet
from rsp_arm.weld import WeldParams, plan_weld

PULSE = 0.24 * math.pi / 180          # rad per servo pulse
ARM = ("joint1", "joint2", "joint3", "joint4", "joint5")
MOVE, SETTLE, PASS, RETRACT = 0, 1, 2, 3
K_RGB_12_17 = np.array([[418.26, 0, 326.03], [0, 419.13, 189.92], [0, 0, 1.0]])   # colour intrinsics read 12/17


def out(**k):
    k.setdefault("wall", round(time.time(), 3))           # 12/20: to match the lines with cam_capture.py pictures
    print(json.dumps(k, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), flush=True)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--servos", required=True, help="servos_arm.yaml")
    ap.add_argument("--view", default="501,501,337,83,500", help="joint1..5 pulses of the view pose")
    ap.add_argument("--expected", default="0.34,0.0,0.09", help="roughly where the seam is, base_link [m]")
    ap.add_argument("--radius", type=float, default=0.15)
    ap.add_argument("--max_len", type=float, default=0.0, help="pass length at most [m]; 0 = the whole seam found, start to end")
    ap.add_argument("--dist", type=float, default=0.10, help="spot distance past the laser exit [m]; 12/20 (choi): with the seam ~0.47 m in front (tag alignment) use 0.25: at 0.10 the camera was 15-19 cm from the seam, too close for depth (~28 cm), so YOLO keypoints could not be lifted to 3D")
    ap.add_argument("--standoff", type=float, default=0.003)
    ap.add_argument("--speed", type=float, default=0.010)
    ap.add_argument("--rate", type=float, default=10.0, help="arm commands per second in the pass")
    ap.add_argument("--slow", type=float, default=2.0, help="moves (not the pass) this many times slower than planned")
    ap.add_argument("--gain", type=float, default=0.5, help="share of the measured side error taken per aim look")
    ap.add_argument("--pass_gain", type=float, default=0.3, help="the same in the pass (looks there are single pictures)")
    ap.add_argument("--settle", type=float, default=1.0, help="wait after each aim move before measuring [s]")
    ap.add_argument("--aim_frames", type=int, default=3, help="pictures per aim look; the median side is used")
    ap.add_argument("--aim_iters", type=int, default=10)
    ap.add_argument("--aim_step", type=float, default=0.008, help="most the aim moves per look [m] (the pass: 0.004)")
    ap.add_argument("--beam_cam", default="13.4,9.9", help="real beam minus the URDF beam, camera x,y [mm] (12/17, 13 spots at 0.19 and 0.95 m)")
    ap.add_argument("--beam_tol", type=float, default=0.008, help="a spot farther than this from the beam line is not the spot [m]")
    ap.add_argument("--measure", default="beam", choices=["beam", "spot", "yolo"],
                    help="beam: the calibrated beam line against the seam in the same depth picture (spot only checks); "
                         "spot: the laser spot against the seam; yolo: the beam against the seam the pose model draws "
                         "in the colour picture (on through the laser's glare), the depth seam if it finds none")
    ap.add_argument("--model", default="/tmp/weld/seam.onnx", help="--measure yolo: the seam pose model (ONNX)")
    ap.add_argument("--plan_from", default="tags", choices=["depth", "tags"],
                    help="with --tags: the plan's seam. tags (12/20 19:4x default): the tags' line; at 340 mm the camera is "
                         "~20 cm from the seam, nearer than the depth camera's ~28 cm, and the depth 'corner' was a line on "
                         "the wall 24.5 mm above the real seam (the tags' line sat on the real corner in the picture). "
                         "depth: the depth corner if it is within 1 cm of the tags' line (height included), 8 deg, 10 cm long")
    ap.add_argument("--yolo_lift", default="plan", choices=["plan", "depth"],
                    help="12/20: how YOLO keypoints become 3D: plan = their rays meet the planned seam's floor face (no "
                         "depth, the camera may be closer than ~28 cm; depth faces as the fallback), depth = the depth "
                         "faces first (12/17-12/20 passes), the plan as the fallback")
    ap.add_argument("--yolo_conf", type=float, default=0.3, help="--measure yolo: least box score")
    ap.add_argument("--min_hit", type=float, default=0.05, help="stop if the beam hits something this near the laser exit [m]")
    ap.add_argument("--save", default="/tmp/weld/looks.npz", help="every look's colour and depth picture, for checking afterwards")
    ap.add_argument("--aim_tol", type=float, default=0.002)
    ap.add_argument("--look_every", type=int, default=3, help="pass rows between spot looks")
    ap.add_argument("--max_lost", type=int, default=0, help="stop the pass after this many looks in a row without a measure; 0 = never (finish with the last correction)")
    ap.add_argument("--look_radius", type=float, default=0.03, help="the seam found again in each look must pass this near the planned one [m]")
    ap.add_argument("--blind_ok", action="store_true", help="(kept for old command lines; the spot is optional now)")
    ap.add_argument("--need_spot", action="store_true", help="stop before the pass unless the laser spot was seen on the beam")
    ap.add_argument("--sync_looks", action="store_true", help="measure with the arm waiting instead of in a thread")
    ap.add_argument("--temp_max", type=float, default=60.0)
    ap.add_argument("--laser_on", type=int, default=25)
    ap.add_argument("--laser_off", type=int, default=60)
    ap.add_argument("--plan_only", action="store_true")
    ap.add_argument("--seam_url", default="http://127.0.0.1:8090/seam",
                    help="the seam viewer's switch, on while this runs (empty: leave it alone)")
    ap.add_argument("--ik", default="soft", choices=["soft", "hard"],
                    help="12/20 soft: the tool pitch may move a little (Arm.ik_soft) so the joints spread each move "
                         "instead of the elbow swinging 10-20 deg near the stretched pose; hard: pitch held (Arm.ik)")
    ap.add_argument("--ik_pitch_w", type=float, default=0.0,
                    help="ik soft: pull toward the planned tool pitch (0 = the pitch is free, 12/20 user: not fixed)")
    ap.add_argument("--ik_pitch_tol", type=float, default=25.0, help="ik soft: the tool pitch stays within this of the plan [deg]")
    ap.add_argument("--direction", default="lr", choices=["lr", "any"],
                    help="12/20 user: weld from the robot's left to its right (lr); any: the planner picks")
    ap.add_argument("--io", default="ros", choices=["ros", "board"],
                    help="ros: servo commands to our rsp container's driver; board: straight to the servo board "
                         "(vendor SDK on the Jetson host, like choi's weld_run) -- no container, no stack switch")
    ap.add_argument("--end_margin_mm", type=float, default=5.0,
                    help="the pass starts and ends this far inside the seam's ends (negative: past them) [mm]")
    ap.add_argument("--corr_limit_mm", type=float, default=60.0, help="most side correction in all [mm]")
    ap.add_argument("--corr_gate_mm", type=float, default=80.0, help="a look whose seam is farther than this is dropped [mm]")
    ap.add_argument("--track", default="lsq", choices=["lsq", "dot"],
                    help="12/20 lsq: the seam is straight, so every usable look is a sample of the side correction the tool "
                         "needs at that place; a least-squares line through all of them (bad ones dropped) is followed, "
                         "rate limited. dot: weld_follow's DotCorrector (a share of each look's error)")
    ap.add_argument("--lsq_prior", type=float, default=0.5, help="weight of the tag seam (correction 0) in looks")
    ap.add_argument("--lsq_slope_prior", type=float, default=2.0, help="weight of 'no slope' in looks at a 10 cm lever")
    ap.add_argument("--lsq_reject_mm", type=float, default=6.0, help="a sample farther than max(this, 3 robust sigma) from the line is dropped")
    ap.add_argument("--lsq_rate_mm_s", type=float, default=15.0, help="most the commanded correction changes per second")
    ap.add_argument("--sag_ff", type=float, default=0.87,
                    help="share of joint2's measured sag (as a side shift of the beam) added to the command before "
                         "any look (12/20 runs 9, 10: 0.87 in both; 0 = off)")
    ap.add_argument("--lsq_local_n", type=int, default=4,
                    help="add the median of the last N looks' distance from the line when over --lsq_local_min_mm "
                         "(12/20: the arm jumped 7~9 mm at once; replay of runs 9-13: 5 mm hits 153 -> 166 of 172); 0 = off")
    ap.add_argument("--ik_rest_w", default="0,0.2,1,0.2",
                    help="pass IK: how hard joints 1-4 are pulled back to the pass's start pose. 12/20: '0,10,0.2,0.2' "
                         "holds joint2 (it then never turns round in the middle, where its play flips) and lets the "
                         "elbow take the reach")
    ap.add_argument("--look_delay_s", type=float, default=0.35,
                    help="a picture shows the command sent this long before it (12/20 run 14: a 10 mm step of the "
                         "command showed 3 rows later; taken as there at once, the needed correction came out 10 mm "
                         "too big and the line overshot 6 mm. Replay of runs 11-14: 3-4 rows best)")
    ap.add_argument("--lsq_local_min_mm", type=float, default=0.0,
                    help="the local bias is 0 while the median is under this (12/21: 2 -> 0, it switched on and off)")
    ap.add_argument("--lsq_local_gain", type=float, default=0.3,
                    help="share of the way the local bias moves to the last looks' median each look (1 = at once; "
                         "12/21 replay of runs 15, 16, 19: 0.3 with --sag_ff_rate_mm_s 8 best)")
    ap.add_argument("--sag2_moving_deg", type=float, default=-3.8,
                    help="joint2's sag while the arm moves left->right in the left half (runs 9-15: -3.6..-4.1; at "
                         "rest -1). Used for the sag feed-forward at the aim and the first --sag2_moving_rows rows, "
                         "while the reads still show the resting sag (run 15: the start 2 cm 9-13 mm short); 0 = off")
    ap.add_argument("--sag2_moving_rows", type=int, default=15)
    ap.add_argument("--sag_ff_rate_mm_s", type=float, default=8.0,
                    help="most that sag part changes per second (12/21: 20 -> 8, joint2's read flips where it turns round)")
    ap.add_argument("--lsq_deadband_mm", type=float, default=0.4, help="changes smaller than this are not sent (no servo dither)")
    ap.add_argument("--trt", default="", help="TensorRT engine folder (Jetson host's onnxruntime): YOLO in ~24 ms instead of ~0.6 s; empty = CPU/CUDA")
    ap.add_argument("--tags", default="", help="empty: the seam from depth (as before). 12/20 (choi): the seam from two AprilTags on the jig wall, e.g. 2:100:62.5,3:-100:62.5 (tag centre 62.5 mm above the seam, user ruler): 'ID:along_mm:rise_mm,...' (along: robot's left +), e.g. 2:100:70,3:-100:70")
    ap.add_argument("--tag_dict", default="DICT_APRILTAG_36h11")
    ap.add_argument("--tag_mm", type=float, default=35.0, help="the measured black square's side [mm] (12/20 tags: the innermost, 35)")
    ap.add_argument("--tag_len", type=float, default=0.40, help="seam length the tags stand for [m] (then cut to --max_len round its middle)")
    ap.add_argument("--tag_frames", type=int, default=8, help="colour pictures per arm pose")
    ap.add_argument("--tag_view", default="501,550,400,90,500",
                    help="joint1..5 pulses to look at the tags from (12/20: the camera 0.30 m up, 0.135 m ahead -> both tags 200 mm "
                         "apart in the picture for a seam 0.32~0.40 m ahead, 0.10~0.20 m up; --view is too close, 0.21 m)")
    ap.add_argument("--tag_view_fallback", default="500,500,336,85,500;500,500,444,94,500",
                    help="with --tag_view here: where to look from if no tag is seen from here (runs 9-12 saw both there)")
    ap.add_argument("--tag_scan", default="0,-40,40", help="joint1 pulse offsets from --tag_view to try until both tags are seen")
    ap.add_argument("--tag_pair_tol", type=float, default=20.0, help="stop if the two tags are this far from their known spacing [mm]")
    ap.add_argument("--replay", default="", help="PC: a frame_grab npz; detect and plan only, no ROS")
    return ap.parse_args()


class Servos:
    """joint angles <-> pulses with servos_arm.yaml (id, direction, offset, limits)."""

    def __init__(self, path):
        with open(path) as f:
            j = yaml.safe_load(f)["joints"]
        self.t = {n: j[n] for n in ARM}

    def pulses(self, q):
        res = {}
        for n, a in zip(ARM, q):
            s = self.t[n]
            p = 500 + s.get("offset", 0) + s.get("direction", 1) * a / PULSE
            lo, hi = s.get("limits", [0, 1000])
            res[int(s["id"])] = int(round(min(max(p, lo + 5), hi - 5)))
        return res

    def angles(self, pulses):
        return np.array([(p - 500 - self.t[n].get("offset", 0)) * PULSE * self.t[n].get("direction", 1) for n, p in zip(ARM, pulses)])


def seam_gap_side(seam, p):
    from rsp_arm.gap import seam_gap
    return seam_gap(seam, p).side


class LsqCorrector:
    """12/20 (user: 실시간 depth + YOLO 추종, 오차제곱 평균 smoothing). The seam is straight, so every usable look is one
    sample of the side correction the tool needs at that place along the seam:
        c = (correction in the arm when the picture was taken) - (side error of the beam from the seam in that picture).
    A line c(a) = c0 + k (a - a_ref) is fitted to all samples by least squares, with the tag seam as a weak prior
    (c0 = 0 with weight `prior` looks, k = 0 with weight `slope_prior` looks at a 10 cm lever); samples farther than
    max(reject, 3 robust sigma) from the line are dropped and the line refitted. The command follows the line at the
    tool's place, at most max_rate [m/s] and not for changes under the deadband. Same interface as DotCorrector
    (update, seek, offset, side, lost, log; gain/step are ignored) plus target_at(tip) and offset_at(tip).

    Sag feed-forward (12/20, from runs 9 and 10): the correction the tool needed was not a line along the seam; it
    stepped by 8~10 mm right of the middle in both runs, where joint2 turns from unfolding to folding and its
    measured sag went from -4 to 0 deg over 5~8 cm (the servo's play taken up the other way). The side shift of
    the beam that joint2's measured sag makes, times 0.87, took the needed correction's spread from 6.1 to ~2 mm
    (fitted on one run, the same on the other; the other joints' sags did not help). So the command is
        line(a) - sag_ff * shift(now)          (the line fitted to c + sag_ff * shift(at the look))
    `feed(shift)` sets the sag part (first call at once, then at most ff_rate per row); `side` stays the line part;
    `total` = side + ff is what the arm is sent (offset)."""

    def __init__(self, seam, rate_hz=10.0, prior=0.5, slope_prior=2.0, reject=0.006, max_rate=0.015,
                 deadband=0.0004, limit=0.060, gate=0.080, seek_step=0.008, sag_ff=0.0, ff_rate=0.020,
                 local_n=0, local_min=0.002, local_gain=1.0):
        from rsp_arm.gap import seam_axes
        self.seam = seam
        self.d, self.s_ax, _ = seam_axes(seam)
        self.rate_hz, self.prior, self.slope_prior = rate_hz, prior, slope_prior
        self.reject, self.max_rate, self.deadband = reject, max_rate, deadband
        self.limit, self.gate, self.seek_step = limit, gate, seek_step
        self.samples: list = []                     # (along, c) [m]
        self.keep = np.zeros(0, bool)
        self.c0, self.k, self.a_ref = 0.0, 0.0, 0.5 * seam.length
        self.side = 0.0                             # the correction commanded now [m]
        self.applied = 0.0                          # set by the caller: the correction when the measured picture was taken
        self.lost, self.log, self.rms = 0, [], None
        self.gain = self.step = 0.0
        self.sag_ff, self.ff_rate = sag_ff, ff_rate
        self.ff, self.ff_fed, self.shift = 0.0, False, 0.0   # the sag part [m]; joint2's beam shift last fed [m]
        # 12/20 run 13: the arm jumped 7~9 mm within one picture (seam and beam distance together, no joint read
        # changed); the line, which drops such samples as outliers, took ~5 cm to follow. local_n > 0: the median
        # of the last local_n samples' distance from the line (outliers too) is added when it is over local_min.
        self.local_n, self.local_min, self.bias = local_n, local_min, 0.0
        # 12/21 run 19, the end (along 300~360): the bias switched on and off round local_min (-3.6 -> 0 -> -3 mm a
        # row) and joint2's sag read flipped -0.6 <-> +0.4 deg where joint2 turns round (sag part +-2 mm a row);
        # the command swung 6 mm in 0.3 s. local_gain < 1: the bias moves that share of the way to the median each
        # look (with local_min 0: no on/off). Replay of runs 15, 16, 19 (current code), with ff_rate 8 mm/s:
        # 5 mm hits 375 -> 385 of 400, along 300-360 max 7.2 -> 5.5 mm, row jumps p95 2.3 -> 1.4 mm.
        self.local_gain = local_gain

    @property
    def total(self) -> float:
        return float(np.clip(self.side + self.ff, -self.limit, self.limit))

    @property
    def offset(self) -> np.ndarray:
        return self.total * self.s_ax

    def feed(self, shift: float) -> float:
        """joint2's measured sag as the beam's side shift [m] now -> the sag part of the command"""
        self.shift = float(shift)
        want = -self.sag_ff * self.shift
        if not self.ff_fed:
            self.ff, self.ff_fed = want, True
        else:
            m = self.ff_rate / self.rate_hz
            self.ff += float(np.clip(want - self.ff, -m, m))
        return self.ff

    def _fit(self):
        A = np.asarray(self.samples, float)
        a_all, c = A[:, 0], A[:, 1]
        keep = np.ones(len(c), bool)
        L2 = 0.1 ** 2
        for _ in range(4):
            w = keep.astype(float)
            # the line's value is held at the kept samples' middle (a prior there only pulls by prior / (n + prior);
            # held at the seam's middle it pulled the start, where the samples are, toward the tag line)
            self.a_ref = float(np.sum(w * a_all) / max(w.sum(), 1e-9))
            x = a_all - self.a_ref
            M = np.array([[w.sum() + self.prior, (w * x).sum()], [(w * x).sum(), (w * x * x).sum() + self.slope_prior * L2]])
            b = np.array([(w * c).sum(), (w * x * c).sum()])
            c0, k = np.linalg.solve(M, b)
            r = c - (c0 + k * x)
            if keep.sum() < 4:
                break
            rk = r[keep]
            thr = max(self.reject, 3.0 * 1.4826 * float(np.median(np.abs(rk - np.median(rk)))))
            new = np.abs(r) <= thr
            if new.sum() < 3 or (new == keep).all():
                break
            keep = new
        self.c0, self.k, self.keep = float(c0), float(k), keep
        self.rms = float(np.sqrt(np.mean(r[keep] ** 2))) if keep.any() else None
        if self.local_n and len(r) >= self.local_n:
            b = float(np.median(r[-self.local_n:]))
            b = b if abs(b) >= self.local_min else 0.0
            self.bias += self.local_gain * (b - self.bias)
        else:
            self.bias = 0.0

    def target_at(self, tip) -> float:
        if not self.samples:
            return self.side
        a = float((np.asarray(tip, float) - self.seam.a) @ self.d)
        return float(np.clip(self.c0 + self.k * (a - self.a_ref) + self.bias, -self.limit, self.limit))

    def offset_at(self, tip) -> np.ndarray:
        """the command for the next row: toward the line at `tip`, rate limited, deadband"""
        dlt = self.target_at(tip) - self.side
        if abs(dlt) >= self.deadband:
            m = self.max_rate / self.rate_hz
            if self.samples and not getattr(self, "caught", False):
                # 12/20 night: the start 1 cm past the plate's end has no seam to aim at; the first looks asked for
                # +15~18 mm and 1.5 mm a row took 30 rows (3 cm of the seam) to get there. Until the command first
                # reaches the line, it goes straight there; after that, the rate limit as before.
                m = self.limit
            self.side = float(np.clip(self.side + np.clip(dlt, -m, m), -self.limit, self.limit))
        if self.samples and abs(self.target_at(tip) - self.side) < 0.002:
            self.caught = True
        return self.offset

    def update(self, spot) -> dict:
        from rsp_arm.gap import seam_gap
        g = seam_gap(self.seam, spot) if spot is not None else None
        if g is None or g.dist > self.gate:
            self.lost += 1
            rec = {"seen": False, "side_mm": None, "corr_mm": self.total * 1000, "lost": self.lost,
                   "far_mm": None if g is None else g.dist * 1000}
            self.log.append(rec)
            return rec
        return self.sample(g.along, g.side, g.standoff)

    def sample(self, along, side, standoff=0.0) -> dict:
        """one look: the beam `side` [m] off the seam at `along` [m], the picture taken with self.applied sent"""
        need = self.applied - side                         # the whole correction the tool needed there
        c = need + self.sag_ff * self.shift                # less the part joint2's sag explains: the line's sample
        base = {"along_mm": along * 1000, "side_mm": side * 1000, "out_mm": standoff * 1000,
                "need_mm": round(need * 1000, 2), "ff_mm": round(self.ff * 1000, 2), "sample_mm": round(c * 1000, 2)}
        self.lost = 0
        self.samples.append((along, c))
        self._fit()
        rec = {"seen": True, **base,
               "used": bool(self.keep[-1]), "fit_c0_mm": round(self.c0 * 1000, 2),
               "fit_mm_per_10cm": round(self.k * 100, 2), "n": int(self.keep.sum()), "bias_mm": round(self.bias * 1000, 2),
               "dropped": int(len(self.keep) - self.keep.sum()),
               "fit_rms_mm": None if self.rms is None else round(self.rms * 1000, 2), "corr_mm": self.total * 1000}
        self.log.append(rec)
        return rec

    def seek(self, sign: float) -> dict:
        """the spot on one face but no seam: before any sample, move toward the corner (as DotCorrector)"""
        self.lost = 0
        if not self.samples and not self.ff_fed:          # 12/20 run 11: with the sag fed, seeking blind went +12 mm
            self.side = float(np.clip(self.side - float(sign) * self.seek_step, -self.limit, self.limit))
        rec = {"seen": False, "seek": float(sign), "side_mm": None, "corr_mm": self.total * 1000}
        self.log.append(rec)
        return rec


def laser_arm(urdf, dist, servos, beam_cam=(0.0, 0.0)):
    """The arm with the laser spot `dist` past the exit as its tip. beam_cam [m]: the real beam's offset from the
    URDF beam in the camera's x, y (measured 12/17: 13.4, 9.9 mm, the same at 0.19 and 0.95 m, so a shift, not a
    tilt); it is turned into the end link's frame (joint5 held at 0, so the camera and the end link are rigid)."""
    j = {x.get("name"): x for x in ET.parse(urdf).getroot().findall("joint")}
    g = np.array([float(v) for v in j["gripper_joint"].find("origin").get("xyz").split()])
    e = np.array([float(v) for v in j["laser_exit_joint"].find("origin").get("xyz").split()])
    tool = np.array([float(g[0]), 0.0, float(g[2] + e[2]) - 0.08 + dist])     # as rl/scripts/sim_weld.py --laser
    if np.any(np.asarray(beam_cam, float) != 0):
        q0 = np.zeros(5)
        R_ee = Arm(urdf).fk(q0)[1]
        R_cam = Arm(urdf, tip="depth_cam_frame").fk(q0[:4])[1]
        tool = tool + R_ee.T @ R_cam @ np.array([beam_cam[0], beam_cam[1], 0.0])
    return Arm(urdf, tool=tuple(tool)).clamp_to_servos(servos)


def beam_in_cam(urdf, beam_cam=(0.0, 0.0)):
    """(point, direction) of the real beam in the camera frame: the URDF's laser exit plus the measured shift."""
    q0 = np.zeros(5)
    Tc = T_of(Arm(urdf, tip="depth_cam_frame"), q0[:4])
    Te = T_of(Arm(urdf, tip="laser_exit_link"), q0)
    o, d = beam_in_camera(Tc, Te, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    return o + np.array([beam_cam[0], beam_cam[1], 0.0]), d


def detect(depth_m, K, cam, q, expected, radius):
    Tc = T_of(cam, q)
    P = depth_to_points(depth_m, K, stride=2) @ Tc[:3, :3].T + Tc[:3, 3]
    why = []
    s = detect_fillet(P, SeamParams(), view=Tc[:3, 3], why=why, expected=(np.asarray(expected), radius))
    return s, why


def tag_seam(io, cam, servos, view_p, args):
    """Both tags -> a Seam in base_link (the same frame and camera model YOLO uses: depth_cam_frame, K_rgb)."""
    from rsp_tag import aruco_seam as A
    from rsp_arm.seam import Seam
    layout = A.parse_layout(args.tags)
    A.configure(dict_name=args.tag_dict, size=args.tag_mm / 1000.0, layout=layout)
    det = A.make_detector()
    obs = {i: [] for i in A.IDS}
    q_used = None
    tag_p = [int(v) for v in args.tag_view.split(",")] if getattr(args, "tag_view", "") else list(view_p)
    for k, off in enumerate([int(v) for v in args.tag_scan.split(",") if v.strip()]):
        p = list(tag_p)
        p[0] += off
        q = servos.angles(p)
        io.send(servos.pulses(q), (3.0 if k == 0 else 1.5) * args.slow / 2, q)
        io.spin(args.settle)
        for _ in range(args.tag_frames):
            rgb, _d = io.frame(time.time())
            if rgb is None:
                continue
            K = io.K_rgb
            Tc = T_of(cam, io.cam_q(q)[:cam.n])
            got = A.collect(det, np.ascontiguousarray(rgb[..., ::-1]), (K[0, 0], K[1, 1], K[0, 2], K[1, 2]), Tc[:3, 3], Tc[:3, :3])
            for i, (P, Rb, err, side) in got.items():
                obs[i].append((P, Rb))
            io.spin(0.1)
        seen = {i: len(v) for i, v in obs.items()}
        out(step="tags", joint1_offset=off, seen=seen, opencv=det.version)
        q_used = q
        if sum(n >= 3 for n in seen.values()) >= 2:
            break
    good = {i: v for i, v in obs.items() if len(v) >= 3}
    if len(good) < 2:
        return None, f"both tags not seen (pictures with each tag: { {i: len(v) for i, v in obs.items()} })", q_used
    r, why = A.seam_from_markers(good, up=(0.0, 0.0, 1.0))
    if r is None:
        return None, why, q_used
    ids = sorted(good)[:2]
    want = abs(A.ALONG[ids[0]] - A.ALONG[ids[1]]) * 1000
    pair = r["info"].get("pair_mm", 0.0)
    if abs(pair - want) > args.tag_pair_tol:
        return None, f"tags {pair:.0f} mm apart, should be {want:.0f} (tag size or a wrong detection)", q_used
    c, yaw = np.asarray(r["c"], float), float(r["yaw"])
    ex = np.array([math.cos(yaw), math.sin(yaw), 0.0])          # into the wall (away from the robot)
    ey = np.array([-math.sin(yaw), math.cos(yaw), 0.0])         # along the seam, robot's left
    n_h, n_v = np.array([0.0, 0.0, 1.0]), -ex                   # face normals toward the viewer: floor plate, wall
    bis = (n_h + n_v) / np.linalg.norm(n_h + n_v)
    L = args.tag_len
    s = Seam(c - 0.5 * L * ey, c + 0.5 * L * ey, ey, (n_h, n_v), bis, 90.0, 0.0, 999,
             {"source": "tags", "c": c.tolist(), "yaw_deg": math.degrees(yaw), **r["info"]})
    return s, None, q_used


def plan(args, arm, seam, q_view):
    if args.max_len > 0:
        seam = trim(seam, args.max_len, np.asarray([float(v) for v in args.expected.split(",")]))
    from rsp_arm.seam import Seam
    if args.direction == "lr" and seam.a[1] < seam.b[1]:      # robot's left is +y: start at the left end
        seam = Seam(seam.b, seam.a, -seam.direction, seam.normals, seam.bisector, seam.angle_deg, seam.rms,
                    seam.n_support, dict(seam.info))
    soft = args.ik_pitch_tol if args.ik == "soft" else 0.0
    pl = plan_weld(arm, seam, WeldParams(speed=args.speed, rate=args.rate, standoff=args.standoff, approach=0.03,
                                         end_margin=args.end_margin_mm / 1000,
                                         soft_pitch_deg=soft, direction="a_to_b" if args.direction == "lr" else "any"),
                   q_start=q_view)
    return seam, pl


class RosIO:
    def __init__(self):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image, JointState
        from servo_controller_msgs.msg import ServosPosition, ServoPosition
        rclpy.init()
        self.rclpy, self.SP, self.S = rclpy, ServosPosition, ServoPosition
        self.n = rclpy.create_node("rsp_weld_follow")
        self.pub = self.n.create_publisher(ServosPosition, "/servo_controller", 10)
        self.rgb = self.depth = self.K_rgb = self.K_depth = None
        self.q_cmd = None                                   # the arm angles last sent [rad, joint1..5]
        self.sag = np.zeros(5)                              # measured - commanded, per joint (our driver's reads)
        self.sag_good = np.zeros(5)                         # the same, but a bad read keeps the last good one (sag_ff)
        self.n.create_subscription(JointState, "/rsp/hw/joint_states_measured", self._meas, 50)
        self.n.create_subscription(Image, "/depth_cam/rgb/image_raw", self._rgb, qos_profile_sensor_data)
        self.n.create_subscription(Image, "/depth_cam/depth/image_raw", self._depth, qos_profile_sensor_data)
        self.n.create_subscription(CameraInfo, "/depth_cam/rgb/camera_info", lambda m: setattr(self, "K_rgb", np.array(m.k).reshape(3, 3)), 10)
        self.n.create_subscription(CameraInfo, "/depth_cam/depth/camera_info", lambda m: setattr(self, "K_depth", np.array(m.k).reshape(3, 3)), 10)
        try:
            from ros_robot_controller_msgs.srv import GetBusServoState
            self.state_srv = self.n.create_client(GetBusServoState, "/ros_robot_controller/bus_servo/get_state")
            self.GBS = GetBusServoState
        except ImportError:
            self.state_srv = None

    def _meas(self, m):
        """one joint per message (rsp_hw read_positions cycle, each arm servo about once a second)."""
        if self.q_cmd is None:
            return
        for name, pos in zip(m.name, m.position):
            if name in ARM:
                k = ARM.index(name)
                d = float(pos) - float(self.q_cmd[k])
                self.sag[k] = d if abs(d) < 0.1 else 0.0      # larger = still moving or a bad read: not a sag
                if abs(d) < 0.1:
                    self.sag_good[k] = d

    def cam_q(self, q):
        """joint angles for the camera's pose: commanded + the last measured sag."""
        return np.asarray(q, float) + self.sag

    def _rgb(self, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        self.rgb = (time.time(), a)

    def _depth(self, m):
        a = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(np.float32) / 1000.0
        self.depth = (time.time(), a)

    def spin(self, s):
        end = time.time() + s
        while time.time() < end:
            self.rclpy.spin_once(self.n, timeout_sec=0.01)

    def ready(self, timeout=15.0):
        """camera pictures and intrinsics in, and our board driver (not just a recorder) on /servo_controller."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.spin(0.1)
            subs = [i.node_name for i in self.n.get_subscriptions_info_by_topic("/servo_controller")]
            driver = [s for s in subs if "rosbag" not in s and "recorder" not in s]
            if self.K_rgb is None and self.rgb is not None and time.time() - t0 > 3.0:   # 12/18: no rgb camera_info
                self.K_rgb = K_RGB_12_17
            if driver and self.rgb is not None and self.depth is not None and self.K_rgb is not None and self.K_depth is not None:
                self.spin(1.0)
                return subs
        raise RuntimeError(f"not ready: subscribers {subs}, rgb {self.rgb is not None}, depth {self.depth is not None}")

    def send(self, pulses: dict, dur: float, q=None):
        if q is not None:
            self.q_cmd = np.asarray(q, float)
        m = self.SP()
        m.duration, m.position_unit = float(dur), "pulse"
        m.position = [self.S(id=int(k), position=float(v)) for k, v in pulses.items()]
        self.pub.publish(m)
        self.spin(dur)

    def frame(self, after: float, timeout=3.0):
        """the first colour and depth pictures received after time `after`."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.spin(0.02)
            if self.rgb and self.depth and self.rgb[0] > after and self.depth[0] > after:
                return self.rgb[1], self.depth[1]
        return None, None

    def temps(self, ids=(19, 20, 21, 22)):
        if self.state_srv is None or not self.state_srv.wait_for_service(timeout_sec=2.0):
            return {}
        from ros_robot_controller_msgs.msg import GetBusServoCmd
        req = self.GBS.Request()
        req.cmd = [GetBusServoCmd(id=i, get_temperature=1) for i in ids]
        f = self.state_srv.call_async(req)
        t0 = time.time()
        while not f.done() and time.time() - t0 < 5:
            self.spin(0.05)
        if not f.done() or f.result() is None:
            return {}
        return {i: int(s.temperature[0]) for i, s in zip(ids, f.result().state) if len(s.temperature)}


def _bus_servo_func(board):
    """the SDK's packet function number for bus servos (PacketFunction.PACKET_FUNC_BUS_SERVO)"""
    mod = sys.modules[type(board).__module__]
    return mod.PacketFunction.PACKET_FUNC_BUS_SERVO


class BoardIO(RosIO):
    """RosIO with the servo commands written straight to the servo board (the vendor SDK over /dev/rrc, as choi's
    weld_run.py does) instead of to our rsp container's driver: no container is needed, so choi's leg alignment
    and this pass run one after the other without taking our stack down and up (12/20 user: the switch was slow).
    Pictures still come over ROS from the camera driver. The arm's measured angles (sag) are read one servo at a
    time between commands, as our driver did.

    12/20 (sag feed-forward): joint2 is read every other time and a read every READ_S, so its sag is at most
    ~0.25 s old (it was 1 s: round robin of 4 at 0.25 s; in run 9 the start's sag change showed 14 rows late)."""

    READ_ORDER = (1, 0, 1, 2, 1, 3)                        # joint index: 2, 1, 2, 3, 2, 4
    READ_S = 0.12

    def __init__(self, device="/dev/rrc"):
        super().__init__()
        try:
            from ros_robot_controller_sdk import Board
        except ImportError:
            sys.path.append("/home/ubuntu/ros2_ws/src/driver/ros_robot_controller/ros_robot_controller")
            from ros_robot_controller_sdk import Board
        self.board = Board(device=device)
        self.board.enable_reception()
        self.servo_t = None
        self._k_read, self._t_read = 0, 0.0
        self._imu = []                                     # board IMU (ax ay az gx gy gz) since the last imu_take

    def imu_take(self):
        """12/20 run 11: the start's 3~4 cm and the ends moved by 10+ mm with the joints' sag reads unchanged; is it
        the body tilting on its legs? -> the body's tilt [deg] (mean accelerometer) and the largest turn rate
        [deg/s] since the last call, for the log."""
        A, self._imu = np.asarray(self._imu, float), []
        if not len(A):
            return None
        ax, ay, az = A[:, :3].mean(0)
        g = A[:, 3:6]
        return {"roll": round(math.degrees(math.atan2(ay, az)), 2),
                "pitch": round(math.degrees(math.atan2(-ax, math.hypot(ay, az))), 2),
                "gyro_max": round(float(np.abs(g).max()), 2), "n": len(A)}

    def set_servos(self, servos):
        self.servo_t = servos.t

    @staticmethod
    def _one(v):
        if isinstance(v, (list, tuple)):
            return v[0] if v else None
        return v

    def _read(self, sid, cmd, fmt, timeout=0.1):
        """one servo read with a timeout. The SDK's bus_servo_read_* wait forever for the reply (queue.get with
        block=True); one lost reply (a checksum failure) hung the 12/20 night run before the laser. Same packet,
        same lock, but give up after `timeout` s."""
        import queue
        import struct
        b = self.board
        if not b.servo_read_lock.acquire(timeout=timeout):
            return None
        try:
            while True:                                           # a late reply from an earlier read
                try:
                    b.bus_servo_queue.get(block=False)
                except queue.Empty:
                    break
            b.buf_write(_bus_servo_func(b), [cmd, int(sid)])
            try:
                data = b.bus_servo_queue.get(timeout=timeout)
            except queue.Empty:
                return None
            r_id, r_cmd, ok, *info = struct.unpack(fmt, data)
            return info[0] if ok == 0 and r_id == int(sid) and info else None
        except Exception:                                         # noqa: BLE001
            return None
        finally:
            b.servo_read_lock.release()

    def read_pulses(self, ids=(19, 20, 21, 22, 23), tries=3):
        out_p = []
        for i in ids:
            v = None
            for _ in range(tries):
                v = self._read(i, 0x05, "<BBbh")
                if v is not None:
                    break
            if v is None:
                return None
            out_p.append(int(v))
        return out_p

    def _read_one(self):
        """the next arm servo's position -> sag (measured - commanded) for that joint"""
        if self.servo_t is None or self.q_cmd is None:
            return
        k = self.READ_ORDER[self._k_read % len(self.READ_ORDER)]
        self._k_read += 1
        t = self.servo_t[ARM[k]]
        p = self._read(int(t["id"]), 0x05, "<BBbh")
        if p is None:
            return
        a = (int(p) - 500 - t.get("offset", 0)) * PULSE * t.get("direction", 1)
        d = a - float(self.q_cmd[k])
        self.sag[k] = d if abs(d) < 0.1 else 0.0
        if abs(d) < 0.1:
            self.sag_good[k] = d

    def spin(self, s):
        end = time.time() + s
        while time.time() < end:
            self.rclpy.spin_once(self.n, timeout_sec=0.01)
            m = self.board.get_imu()
            if m is not None:
                self._imu.append(m)
                del self._imu[:-200]
            if time.time() - self._t_read > self.READ_S and end - time.time() > 0.02:
                self._t_read = time.time()
                self._read_one()

    def ready(self, timeout=15.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.spin(0.1)
            if self.K_rgb is None and self.rgb is not None and time.time() - t0 > 3.0:
                self.K_rgb = K_RGB_12_17
            if self.rgb is not None and self.depth is not None and self.K_rgb is not None and self.K_depth is not None:
                self.spin(0.5)
                return ["board"]
        raise RuntimeError(f"not ready: rgb {self.rgb is not None}, depth {self.depth is not None}")

    def send(self, pulses: dict, dur: float, q=None):
        if q is not None:
            self.q_cmd = np.asarray(q, float)
        self.board.bus_servo_set_position(float(dur), [[int(k), int(v)] for k, v in pulses.items()])
        self.spin(dur)

    def temps(self, ids=(19, 20, 21, 22)):
        out_t = {}
        for i in ids:
            for _ in range(3):
                v = self._read(i, 0x09, "<BBbB")
                if v is not None:
                    out_t[i] = int(v)
                    break
        return out_t


class SeamSwitch:
    """The seam viewer's "weld" switch (tools/jetson/seam_view.py): on, kept on every 3 s, off. Errors only
    mean there is no viewer; they never stop the weld."""

    def __init__(self, url: str):
        import threading
        self.url, self.on = url, False
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._keep, daemon=True)

    def _post(self, on: bool) -> bool:
        import urllib.request
        try:
            req = urllib.request.Request(self.url, data=json.dumps({"src": "weld", "on": on}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=0.5).read()
            return True
        except Exception:                                         # noqa: BLE001
            return False

    def _keep(self):
        while not self.stop.wait(3.0):
            self._post(True)

    def start(self):
        if self.url:
            self.on = self._post(True)
            out(step="seam_view", on=self.on, url=self.url)
            if self.on:
                self.thread.start()

    def end(self):
        if self.on:
            self.stop.set()
            self._post(False)


def _stop_signal(signum, frame):
    raise KeyboardInterrupt


def main():
    args = parse()
    import signal
    for _sig in (signal.SIGTERM, signal.SIGHUP):          # 12/20: a dropped ssh or a kill = Ctrl+C (laser off, arm holds)
        try:
            signal.signal(_sig, _stop_signal)
        except (ValueError, OSError):
            pass
    servos = Servos(args.servos)
    bc = [float(v) / 1000 for v in args.beam_cam.split(",")]
    arm = laser_arm(args.urdf, args.dist, args.servos, bc)
    beam = beam_in_cam(args.urdf, bc)
    cam = Arm(args.urdf, tip="depth_cam_frame")
    view_p = [int(v) for v in args.view.split(",")]
    q_view = servos.angles(view_p)
    expected = [float(v) for v in args.expected.split(",")]

    if args.replay:                                                   # PC: detect and plan from a saved frame
        d = np.load(args.replay)
        K = (422.32, 423.10, 317.84, 199.88)
        s, why = detect(d["depth"].astype(float) / 1000.0, K, cam, q_view[:cam.n], expected, args.radius)
        if s is None:
            out(step="detect", ok=False, why=why); return 1
        out(step="detect", ok=True, seam=seam_to_dict(s), length=s.length)
        seam, pl = plan(args, arm, s, q_view)
        out(step="plan", ok=pl.ok, reason=pl.reason, rows=len(pl.Q), pitch_deg=math.degrees(pl.pitch),
            pass_rows=int((pl.phase == PASS).sum()), seam=seam_to_dict(seam),
            pulses_min=np.min([list(servos.pulses(q).values()) for q in pl.Q], axis=0),
            pulses_max=np.max([list(servos.pulses(q).values()) for q in pl.Q], axis=0))
        if "rgb" in d.files:
            uv = find_spot(d["rgb"])
            out(step="spot_in_replay", uv=uv)
        return 0 if pl.ok else 1

    io = BoardIO() if args.io == "board" else RosIO()
    if args.io == "board":
        io.set_servos(servos)
    import threading as _th
    yolo_box = {}

    def _load_yolo():
        if args.measure != "yolo":
            return
        try:
            from rsp_arm.seam_yolo import SeamYolo
            t0 = time.time()
            yolo_box["m"] = SeamYolo(args.model, conf=args.yolo_conf, trt_cache=args.trt or None)
            yolo_box["load_s"] = round(time.time() - t0, 1)
        except Exception as e:                                    # noqa: BLE001
            yolo_box["err"] = repr(e)

    yolo_th = _th.Thread(target=_load_yolo, daemon=True)
    yolo_th.start()                                               # loads while the tags are measured
    out(step="ready", subscribers=io.ready())
    seam_view = SeamSwitch(args.seam_url)
    seam_view.start()
    laser = {"on": False}

    def set_laser(on):
        io.send({24: args.laser_on if on else args.laser_off}, 0.4)
        io.spin(1.2 if on else 0.6)
        laser["on"] = on

    q_now = q_view.copy()
    looks_ref = []
    try:
        # 1-2: view and detect
        here = None
        if args.tag_view == "here" and hasattr(io, "read_pulses"):
            # 12/20 night (user: "고개 한번 숙이고 용접 ... 완전 바로 붙여"): right after the leg alignment the arm is
            # already looking at the tags; measure them from there (no move to a view pose and back)
            here = io.read_pulses()
            out(step="here", pulses=here)
        if here is not None:
            view_p = list(here)
            q_view = servos.angles(view_p)
            args.tag_view, args.tag_scan = ",".join(str(v) for v in here), "0"
            io.q_cmd = q_view.copy()
        elif args.tag_view == "here":
            args.tag_view = "501,550,400,90,500"
        if not args.plan_only and here is None:
            io.send(servos.pulses(q_view), 3.0 * args.slow / 2, q_view)
            io.spin(1.0)
        if io.q_cmd is None:
            io.q_cmd = q_view.copy()
            io.spin(2.5)                                   # a measured read of each arm servo
        seams = []
        if args.tags:
            s_t, why_t, q_t = tag_seam(io, cam, servos, view_p, args)
            # 12/20 run 13: after the leg alignment the arm was at 567/160 (joint3/4), not 336/85 as in runs 9-10,
            # and saw no tag from there: go to the pose the tags were seen from and scan as before. 12/21 run 20
            # (robot moved by hand, then aligned): from 336/85 the tags sat cut at the picture's top edge; choi's
            # survey pose 444/94 looks higher. Poses separated by ';', tried in turn.
            for fb in [v.strip() for v in (args.tag_view_fallback or "").split(";") if v.strip()]:
                if s_t is not None or here is None:
                    break
                out(step="tags_here_failed", why=why_t, to=fb)
                view_p = [int(v) for v in fb.split(",")]
                q_view = servos.angles(view_p)
                args.tag_view, args.tag_scan = fb, "0,-40,40"
                io.send(servos.pulses(q_view), 3.0 * args.slow / 2, q_view)
                io.spin(1.0)
                s_t, why_t, q_t = tag_seam(io, cam, servos, view_p, args)
            if s_t is None:
                out(step="detect", ok=False, how="tags", why=why_t)
                raise RuntimeError(f"tags: {why_t}")
            ci = s_t.info["c"]
            out(step="detect", ok=True, how="tags", seam=seam_to_dict(s_t), centre=ci, yaw_deg=s_t.info["yaw_deg"],
                pair_mm=s_t.info.get("pair_mm"), spread_mm=s_t.info.get("spread_mm"))
            args.expected = ",".join(f"{v:.4f}" for v in ci)        # trim (--max_len) round the tags' middle
            io.send(servos.pulses(q_view), 1.5 * args.slow / 2, q_view)
            io.spin(args.settle)
            seams = [s_t]
            try:                         # 12/20 (user: "depth는 초기 계획기"): the depth corner near the tags' seam is the plan
                _, dep = io.frame(time.time())
                sd, why_d = (detect(dep, io.K_depth, cam, io.cam_q(q_view)[:cam.n], ci, 0.08) if dep is not None
                             else (None, "no depth picture"))
                if sd is not None:
                    m = 0.5 * (sd.a + sd.b)
                    dl = s_t.direction / np.linalg.norm(s_t.direction)
                    off = (m - np.asarray(ci)) - ((m - np.asarray(ci)) @ dl) * dl
                    ang = math.degrees(math.acos(min(1.0, abs(float(dl @ (sd.direction / np.linalg.norm(sd.direction)))))))
                    use = args.plan_from == "depth" and np.linalg.norm(off) < 0.01 and ang < 8.0 and sd.length > 0.10
                    out(step="depth_check", off_mm=(off * 1000).round(1), angle_deg=ang, length_mm=sd.length * 1000,
                        plan_from="depth" if use else "tags")
                    if use:
                        seams = [sd]
                else:
                    out(step="depth_check", found=False, why=why_d, plan_from="tags")
            except Exception as e:
                out(step="depth_check", error=str(e), plan_from="tags")
        for _ in range(0 if args.tags else 2):
            _, dep = io.frame(time.time())
            if dep is None:
                raise RuntimeError("no depth picture")
            s, why = detect(dep, io.K_depth, cam, io.cam_q(q_view)[:cam.n], expected, args.radius)
            out(step="detect", ok=s is not None, why=why, seam=seam_to_dict(s) if s else None)
            if s is not None:
                seams.append(s)
            io.spin(0.3)
        # the same LINE twice (12/20: the ends differ by 10+ cm between two pictures, the depth's extent of the
        # corner varies; the line itself agreed within millimetres)
        def same_line(s0, s1):
            d0 = s0.direction / np.linalg.norm(s0.direction)
            m1 = 0.5 * (s1.a + s1.b)
            off = np.linalg.norm((m1 - s0.a) - ((m1 - s0.a) @ d0) * d0)
            return abs(d0 @ (s1.direction / np.linalg.norm(s1.direction))) > 0.996 and off < 0.01
        if not args.tags and (len(seams) < 2 or not same_line(seams[0], seams[1])):
            raise RuntimeError("seam not found twice in the same place")
        # 3: plan, on the longer of the two (the whole seam, start to end)
        seam, pl = plan(args, arm, max(seams, key=lambda x: x.length), q_view)
        out(step="plan", ok=pl.ok, reason=pl.reason, rows=len(pl.Q), pass_rows=int((pl.phase == PASS).sum()),
            pitch_deg=math.degrees(pl.pitch), start=pl.tip[pl.phase == PASS][0] if pl.ok else None,
            end=pl.tip[pl.phase == PASS][-1] if pl.ok else None, length=seam.length, seam=seam_to_dict(seam))
        if not pl.ok or args.plan_only:
            return 0 if pl.ok else 1
        t = io.temps()
        out(step="temps", temps=t)
        if t and max(t.values()) > args.temp_max:
            raise RuntimeError(f"servo too hot: {t}")
        yolo = None
        if args.measure == "yolo":
            t_y = time.time()
            yolo_th.join()                                    # loaded since the start (12/20 night: no wait here)
            yolo = yolo_box.get("m")
            if yolo is None:
                raise RuntimeError(f"YOLO did not load: {yolo_box.get('err')}")
            out(step="yolo", provider=getattr(yolo, "provider", "?"), load_s=yolo_box.get("load_s"),
                waited_s=round(time.time() - t_y, 1))
        # 4: to the start, laser on, aim
        k0 = int(np.argmax(pl.phase == PASS))
        for q in pl.Q[:k0]:
            io.send(servos.pulses(q), args.slow / args.rate, q)
            q_now = q
        set_laser(True)
        if args.track == "lsq":
            corr = LsqCorrector(seam, rate_hz=args.rate, prior=args.lsq_prior, slope_prior=args.lsq_slope_prior,
                                reject=args.lsq_reject_mm / 1000, max_rate=args.lsq_rate_mm_s / 1000,
                                deadband=args.lsq_deadband_mm / 1000, limit=args.corr_limit_mm / 1000,
                                gate=args.corr_gate_mm / 1000, sag_ff=args.sag_ff,
                                ff_rate=args.sag_ff_rate_mm_s / 1000, local_n=args.lsq_local_n,
                                local_min=args.lsq_local_min_mm / 1000, local_gain=args.lsq_local_gain)
        else:
            corr = DotCorrector(seam, gain=args.gain)
        hows_l = []
        spot_seen = []
        looks = {"rgb": [], "depth": [], "info": []}
        looks_ref.append(looks)


        def see(rgb, dep, q):
            """spot and seam in the same picture (dot_follow.look); the colour K for both (depth is registered)."""
            t0 = time.time()
            uv = find_spots(rgb) if rgb is not None else None
            if dep is None and args.measure != "yolo":
                return None, {"how": "no_depth", "uv": uv}
            Tc = T_of(cam, io.cam_q(q)[:cam.n])
            if dep is not None:
                sp_s, info_s = look(seam, uv, dep, io.K_rgb, Tc, beam=beam, beam_tol=args.beam_tol, radius=args.look_radius)
            else:                                             # 12/20 yolo + plan: no depth needed
                sp_s, info_s = None, {"how": "no_depth"}
            sp, info = None, {"how": "spot_only"}
            if args.measure == "yolo" and rgb is not None:
                r = yolo(rgb)
                if r is None:
                    info = {"how": "no_yolo", "why": "no box"}
                else:
                    sp, info = yolo_gap(seam, r.xy, r.kconf, dep, io.K_rgb, Tc, beam, lift=args.yolo_lift)
                    info["yolo"] = {"conf": round(r.conf, 3), "kp": np.round(r.xy, 1).tolist()}
            if sp is None and args.measure != "spot" and dep is not None:   # yolo found nothing: the depth seam
                why_y = info if args.measure == "yolo" else None
                sp, info = beam_gap(seam, dep, io.K_rgb, Tc, beam, args.dist, radius=args.look_radius + 0.01)
                if why_y is not None:
                    info["yolo_miss"] = why_y
            on_beam = [c for c in info_s.get("cands", []) if c[4] <= args.beam_tol * 1000 and 30 <= c[2] <= 300]
            if info_s["how"] not in ("no_spot", "no_pick", "off_beam", "no_depth") or on_beam:
                spot_seen.append(True)                        # the laser is on: a spot on the beam line
            if sp is None:                                    # no seam near the beam: the spot's own measure
                sp, info = sp_s, info_s
            else:                                             # the spot only as a check of the beam calibration
                info["spot_check"] = {k: info_s.get(k) for k in ("how", "t_mm", "miss_mm", "depth_gap_mm")}
                if sp_s is not None:
                    info["spot_check"]["side_mm"] = float(seam_gap_side(seam, sp_s) * 1000)
            hows_l.append(info["how"])
            if rgb is not None:
                looks["rgb"].append(rgb.copy())
                looks["depth"].append(np.asarray(dep, np.float32).copy() if dep is not None else np.zeros(rgb.shape[:2], np.float32))
                looks["info"].append(json.dumps({**info, "q": list(map(float, q))}, default=float))
            hit = info.get("spot_check", info)                      # the spot's own distance along the beam
            if hit.get("t_mm") is not None and hit.get("how") not in ("off_beam", "no_pick") and hit["t_mm"] < args.min_hit * 1000:
                raise RuntimeError(f"the beam hits something {hit['t_mm']:.0f} mm past the exit (< --min_hit): too close")
            return sp, {"uv": uv, **info, "look_ms": round(1000 * (time.time() - t0))}

        tip0 = pl.tip[k0]
        q_rest = q_now.copy()                                 # ik_soft pulls joint2..4 back toward this pose
        w_rest = tuple(float(v) for v in args.ik_rest_w.split(","))
        ff_on = isinstance(corr, LsqCorrector) and args.sag_ff > 0

        def sag_shift(q, start=False):
            """the beam's side shift [m] that joint2's last measured sag makes at q (see LsqCorrector); start:
            at least --sag2_moving_deg (the sag it will have once moving)"""
            dq = np.zeros(len(q))
            dq[1] = getattr(io, "sag_good", io.sag)[1]
            if start and args.sag2_moving_deg:
                dq[1] = min(dq[1], math.radians(args.sag2_moving_deg))
            return float((arm.fk(np.asarray(q, float) + dq)[0] - arm.fk(q)[0]) @ corr.s_ax)

        def total():
            return corr.total if hasattr(corr, "total") else corr.side

        def ik(p, q):
            return arm.ik_soft(p, pl.pitch, q, rest=q_rest, w_pitch=args.ik_pitch_w,
                                pitch_tol_deg=args.ik_pitch_tol, w_rest=w_rest) if args.ik == "soft" else arm.ik(p, pl.pitch, q)
        corr.step = args.aim_step
        corr.gain = args.gain
        for it in range(args.aim_iters):
            io.spin(args.settle)                              # let the arm stop shaking before it is measured
            if ff_on and it == 0:                             # joint2's sag known before any look: aim with it
                corr.feed(sag_shift(q_now, start=True))
                q_new, ok = ik(tip0 + corr.offset, q_now)
                if ok and abs(corr.ff) > 0.001:
                    io.send(servos.pulses(q_new), 0.5, q_new)
                    q_now = q_new
                    io.spin(args.settle)
            # several pictures, the median side (12/17 evening: single looks flipped by +-8 mm between aims)
            got = []
            for _ in range(args.aim_frames):
                rgb, dep = io.frame(time.time())
                sp_i, info_i = see(rgb, dep, q_now)
                got.append((sp_i, info_i))
            ok_l = [(seam_gap_side(seam, g[0]), g) for g in got if g[0] is not None]
            if ok_l:
                ok_l.sort(key=lambda x: x[0])
                sp, info = ok_l[len(ok_l) // 2][1]
                info = {**info, "sides_mm": [round(x[0] * 1000, 1) for x in ok_l]}
            else:
                sp, info = got[-1]
            if hasattr(corr, "applied"):
                corr.applied = total()
            if ff_on:
                corr.shift = sag_shift(q_now, start=True)
            rec = corr.seek(info["seek"]) if info["how"] == "seek" else corr.update(sp)
            if hasattr(corr, "target_at") and rec.get("seen"):
                corr.side = corr.target_at(tip0)
                rec["corr_mm"] = total() * 1000
            out(step="aim", iter=it, spot=sp, sag_deg=np.degrees(io.sag), **{**info, **rec})
            if rec["seen"] and abs(rec["side_mm"]) < args.aim_tol * 1000:
                break
            if not rec["seen"]:                               # no seam where the pass starts (past the plate's end):
                break                                         # the pass's own looks correct it (12/20 night)
            q_new, ok = ik(tip0 + corr.offset, q_now)
            if ok:
                io.send(servos.pulses(q_new), 0.8, q_new)
                q_now = q_new
        corr.step = 0.004
        corr.gain = args.pass_gain
        if args.need_spot and not spot_seen:
            raise RuntimeError("laser spot not seen at the start (--blind_ok to go on without it)")
        # 5: the pass
        # Real time (default): a worker thread measures on the newest depth picture while this loop keeps sending
        # the rows at --rate; each result is applied as soon as it is there (a look takes ~0.3 s on the Jetson).
        # --sync_looks: measure every --look_every rows with the arm waiting (the fake-robot tests).
        import threading
        lock, results, shared = threading.Lock(), [], {"q": q_now.copy(), "c": total(), "stop": False,
                                                       "hist": [(time.time(), total())]}

        def sent_at(t):
            """the total correction sent last before time t (the arm's state that a picture taken at t shows)"""
            h = shared["hist"]
            if t < h[0][0] - 5.0:                         # not a wall-clock stamp (the fake robot's): the latest
                return shared["c"]
            c = h[0][1]
            for tt, cc_ in h:
                if tt > t:
                    break
                c = cc_
            return c

        def worker():
            last = 0.0
            while not shared["stop"]:
                d, c = io.depth, io.rgb
                if d is None or d[1] is None or d[0] <= last:
                    time.sleep(0.01)
                    continue
                last = d[0]
                with lock:
                    qq = shared["q"].copy()
                    cc = sent_at(d[0] - args.look_delay_s)
                try:
                    r = see(c[1] if c else None, d[1], qq)
                except Exception as e:                        # noqa: BLE001
                    r = (None, {"how": "error", "why": str(e)})
                with lock:
                    results.append((r, cc))

        th = None
        if not args.sync_looks:
            th = threading.Thread(target=worker, daemon=True)
            th.start()
        k = 0
        try:
            for q, ph, tip in zip(pl.Q[k0:], pl.phase[k0:], pl.tip[k0:]):
                if ph != PASS:
                    break
                if ff_on:
                    corr.feed(sag_shift(q_now, start=k < args.sag2_moving_rows))
                off = corr.offset_at(tip) if hasattr(corr, "offset_at") else corr.offset
                q_new, ok = ik(tip + off, q_now)
                q_now = q_new if ok else q_now
                with lock:
                    shared["q"], shared["c"] = q_now.copy(), total()
                    shared["hist"].append((time.time(), total()))
                    del shared["hist"][:-100]
                io.send(servos.pulses(q_now), 1.0 / args.rate, q_now)
                k += 1
                if args.sync_looks:
                    new = [(see(io.rgb[1], io.depth[1], q_now), total())] if k % args.look_every == 0 else []
                else:
                    with lock:
                        new, results[:] = results[:], []
                stop = False
                for (sp, info), cc in new:
                    if info.get("how") == "error":
                        raise RuntimeError(info["why"])
                    if hasattr(corr, "applied"):
                        corr.applied = cc
                    if ff_on:
                        corr.shift = sag_shift(q_now, start=k < args.sag2_moving_rows)
                    rec = corr.seek(info["seek"]) if info["how"] == "seek" else corr.update(sp)
                    out(step="pass", row=k, spot=sp, sag_deg=np.degrees(io.sag), **{**info, **rec},
                        imu=io.imu_take() if hasattr(io, "imu_take") else None)
                    if args.max_lost and corr.lost >= args.max_lost:
                        out(step="pass_stopped", why=f"no usable measure in {corr.lost} looks in a row", row=k)
                        stop = True
                if stop:
                    break
        finally:
            shared["stop"] = True
            if th is not None:
                th.join(2.0)
        # 6: back: laser off, straight out of the corner from where the arm is, then the view pose
        set_laser(False)
        q_out, ok = arm.ik(arm.fk(q_now)[0] + 0.03 * seam.bisector, pl.pitch, q_now)
        if ok:
            io.send(servos.pulses(q_out), 1.5 * args.slow / 2, q_out)
        io.send(servos.pulses(q_view), 3.0 * args.slow / 2, q_view)
        if isinstance(corr, LsqCorrector):
            out(step="lsq", n=int(corr.keep.sum()), dropped=int(len(corr.keep) - corr.keep.sum()),
                c0_mm=round(corr.c0 * 1000, 2), mm_per_10cm=round(corr.k * 100, 2),
                rms_mm=None if corr.rms is None else round(corr.rms * 1000, 2))
        seen = [r for r in corr.log if r["seen"]]
        hows = {h: hows_l.count(h) for h in set(hows_l)}
        side = np.array([r["side_mm"] for r in seen]) if seen else np.array([np.nan])
        out(step="done", rows_done=k, rows_planned=int((pl.phase == PASS).sum()), looks=len(corr.log), seen=len(seen), how=hows, side_mm_mean=float(np.mean(side)),
            side_mm_absmax=float(np.max(np.abs(side))), correction_mm=total() * 1000, temps=io.temps())
        return 0
    except KeyboardInterrupt:
        out(step="stopped", why="Ctrl+C: laser off, the arm holds")
        return 130
    except Exception as e:                                        # noqa: BLE001  (report, laser off, hold)
        out(step="error", why=str(e))
        return 1
    finally:
        if looks_ref and looks_ref[0]["rgb"] and args.save:
            try:
                L = looks_ref[0]
                np.savez_compressed(args.save, rgb=np.array(L["rgb"]), depth=np.array(L["depth"]), info=np.array(L["info"]))
                out(step="saved", path=args.save, looks=len(L["rgb"]))
            except Exception as e:                                # noqa: BLE001
                out(step="save_failed", why=str(e))
        if laser["on"] or not args.plan_only:
            try:
                set_laser(False)
            except Exception:                                    # noqa: BLE001
                pass
        seam_view.end()


if __name__ == "__main__":
    sys.exit(main())
