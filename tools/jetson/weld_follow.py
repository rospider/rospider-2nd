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
    print(json.dumps(k, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), flush=True)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--servos", required=True, help="servos_arm.yaml")
    ap.add_argument("--view", default="501,501,337,83,500", help="joint1..5 pulses of the view pose")
    ap.add_argument("--expected", default="0.34,0.0,0.09", help="roughly where the seam is, base_link [m]")
    ap.add_argument("--radius", type=float, default=0.15)
    ap.add_argument("--max_len", type=float, default=0.0, help="pass length at most [m]; 0 = the whole seam found, start to end")
    ap.add_argument("--dist", type=float, default=0.10, help="spot distance past the laser exit [m]")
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


def plan(args, arm, seam, q_view):
    if args.max_len > 0:
        seam = trim(seam, args.max_len, np.asarray([float(v) for v in args.expected.split(",")]))
    pl = plan_weld(arm, seam, WeldParams(speed=args.speed, rate=args.rate, standoff=args.standoff, approach=0.03), q_start=q_view)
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


def main():
    args = parse()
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

    io = RosIO()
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
        if not args.plan_only:
            io.send(servos.pulses(q_view), 3.0 * args.slow / 2, q_view)
            io.spin(1.0)
        if io.q_cmd is None:
            io.q_cmd = q_view.copy()
            io.spin(2.5)                                   # a measured read of each arm servo
        seams = []
        for _ in range(2):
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
        if len(seams) < 2 or not same_line(seams[0], seams[1]):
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
        # 4: to the start, laser on, aim
        k0 = int(np.argmax(pl.phase == PASS))
        for q in pl.Q[:k0]:
            io.send(servos.pulses(q), args.slow / args.rate, q)
            q_now = q
        set_laser(True)
        corr = DotCorrector(seam, gain=args.gain)
        hows_l = []
        spot_seen = []
        looks = {"rgb": [], "depth": [], "info": []}
        looks_ref.append(looks)

        yolo = None
        if args.measure == "yolo":
            from rsp_arm.seam_yolo import SeamYolo
            yolo = SeamYolo(args.model, conf=args.yolo_conf)

        def see(rgb, dep, q):
            """spot and seam in the same picture (dot_follow.look); the colour K for both (depth is registered)."""
            t0 = time.time()
            uv = find_spots(rgb) if rgb is not None else None
            if dep is None:
                return None, {"how": "no_depth", "uv": uv}
            Tc = T_of(cam, io.cam_q(q)[:cam.n])
            sp_s, info_s = look(seam, uv, dep, io.K_rgb, Tc, beam=beam, beam_tol=args.beam_tol, radius=args.look_radius)
            sp, info = None, {"how": "spot_only"}
            if args.measure == "yolo" and rgb is not None:
                r = yolo(rgb)
                if r is None:
                    info = {"how": "no_yolo", "why": "no box"}
                else:
                    sp, info = yolo_gap(seam, r.xy, r.kconf, dep, io.K_rgb, Tc, beam)
                    info["yolo"] = {"conf": round(r.conf, 3), "kp": np.round(r.xy, 1).tolist()}
            if sp is None and args.measure != "spot":                 # yolo found nothing: the depth seam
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
                looks["rgb"].append(rgb.copy()); looks["depth"].append(np.asarray(dep, np.float32).copy())
                looks["info"].append(json.dumps({**info, "q": list(map(float, q))}, default=float))
            hit = info.get("spot_check", info)                      # the spot's own distance along the beam
            if hit.get("t_mm") is not None and hit.get("how") not in ("off_beam", "no_pick") and hit["t_mm"] < args.min_hit * 1000:
                raise RuntimeError(f"the beam hits something {hit['t_mm']:.0f} mm past the exit (< --min_hit): too close")
            return sp, {"uv": uv, **info, "look_ms": round(1000 * (time.time() - t0))}

        tip0 = pl.tip[k0]
        corr.step = args.aim_step
        corr.gain = args.gain
        for it in range(args.aim_iters):
            io.spin(args.settle)                              # let the arm stop shaking before it is measured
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
            rec = corr.seek(info["seek"]) if info["how"] == "seek" else corr.update(sp)
            out(step="aim", iter=it, spot=sp, sag_deg=np.degrees(io.sag), **info, **rec)
            if rec["seen"] and abs(rec["side_mm"]) < args.aim_tol * 1000:
                break
            q_new, ok = arm.ik(tip0 + corr.offset, pl.pitch, q_now)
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
        lock, results, shared = threading.Lock(), [], {"q": q_now.copy(), "stop": False}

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
                try:
                    r = see(c[1] if c else None, d[1], qq)
                except Exception as e:                        # noqa: BLE001
                    r = (None, {"how": "error", "why": str(e)})
                with lock:
                    results.append(r)

        th = None
        if not args.sync_looks:
            th = threading.Thread(target=worker, daemon=True)
            th.start()
        k = 0
        try:
            for q, ph, tip in zip(pl.Q[k0:], pl.phase[k0:], pl.tip[k0:]):
                if ph != PASS:
                    break
                q_new, ok = arm.ik(tip + corr.offset, pl.pitch, q_now)
                q_now = q_new if ok else q_now
                with lock:
                    shared["q"] = q_now.copy()
                io.send(servos.pulses(q_now), 1.0 / args.rate, q_now)
                k += 1
                if args.sync_looks:
                    new = [see(io.rgb[1], io.depth[1], q_now)] if k % args.look_every == 0 else []
                else:
                    with lock:
                        new, results[:] = results[:], []
                stop = False
                for sp, info in new:
                    if info.get("how") == "error":
                        raise RuntimeError(info["why"])
                    rec = corr.seek(info["seek"]) if info["how"] == "seek" else corr.update(sp)
                    out(step="pass", row=k, spot=sp, sag_deg=np.degrees(io.sag), **info, **rec)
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
        seen = [r for r in corr.log if r["seen"]]
        hows = {h: hows_l.count(h) for h in set(hows_l)}
        side = np.array([r["side_mm"] for r in seen]) if seen else np.array([np.nan])
        out(step="done", rows_done=k, rows_planned=int((pl.phase == PASS).sum()), looks=len(corr.log), seen=len(seen), how=hows, side_mm_mean=float(np.mean(side)),
            side_mm_absmax=float(np.max(np.abs(side))), correction_mm=corr.side * 1000, temps=io.temps())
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
