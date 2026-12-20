#!/usr/bin/env python3
"""Arm-only YOLO scan: turn arm joint1 (left-right) step by step from where the arm is, and at each step run the
seam pose model on the arm camera's colour picture. Checks how well YOLO finds the seam as the view moves.
**Moves the arm (joint1 only; the legs, the other arm joints and the laser are not commanded): only on the
user's go-ahead.** (2026-12-20, user: "로봇 팔만 움직이면서 찾아보고 잘 찾나 봐")

Runs inside the `rsp` container (drive mode); tools/jetson/arm_yolo_scan.sh copies it in with weld_follow.py
(RosIO, Servos), src/rsp_arm, servos_arm.yaml and the model.

  start   the arm's joint1..5 from /controller_manager/joint_states (our driver: last command or start read)
  steps   joint1 = start + each of --offsets [pulses, 1000 pulses = 240 deg], --move s to get there, --settle s,
          then one colour picture -> YOLO; one JSON line and an annotated picture per step
  --j3    first lean joint3 by this many pulses (the camera looks lower), taken back at the end
  end     joint1 (and joint3) back to the start (also on Ctrl+C or an error)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from weld_follow import ARM, RosIO, Servos  # noqa: E402

from rsp_arm.seam_yolo import SeamYolo, draw_seam  # noqa: E402


def out(**kw):
    print(json.dumps(kw, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", default="0,-40,-80,-120,-80,-40,0,40,80,120,80,40,0",
                    help="joint1 pulses from its start, in order (40 pulses = 9.6 deg)")
    ap.add_argument("--max_off", type=int, default=150, help="refuse offsets larger than this [pulses]")
    ap.add_argument("--move", type=float, default=1.5, help="seconds for each step's move")
    ap.add_argument("--settle", type=float, default=1.0, help="wait after the move before the picture [s]")
    ap.add_argument("--servos", default="servos_arm.yaml")
    ap.add_argument("--model", default="seam.onnx")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--shots", default="shots", help="annotated pictures, one per step")
    ap.add_argument("--j3", type=int, default=0, help="joint3 pulses added before the sweep and taken back after it "
                    "(negative leans forward, toward the 12/17 view pose 337; at most 60)")
    ap.add_argument("--dry", action="store_true", help="read the start pose and run YOLO once; send nothing")
    a = ap.parse_args()
    offs = [int(v) for v in a.offsets.split(",")]
    if max(abs(o) for o in offs) > a.max_off:
        out(step="refuse", why=f"offset over --max_off {a.max_off}")
        return 1
    if abs(a.j3) > 60:
        out(step="refuse", why="--j3 over 60 pulses")
        return 1
    os.makedirs(a.shots, exist_ok=True)

    servos = Servos(a.servos)
    j1, j3 = servos.t["joint1"], servos.t["joint3"]
    lo, hi = j1.get("limits", [0, 1000])
    lo3, hi3 = j3.get("limits", [0, 1000])
    yolo = SeamYolo(a.model, conf=a.conf)
    io = RosIO()

    from sensor_msgs.msg import Image, JointState
    meas, pic = {}, {}

    def on_meas(m):
        for n, p in zip(m.name, m.position):
            if n in ARM:
                meas[n] = float(p)

    def on_rgb(m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        pic["t"], pic["bgr"] = time.time(), (img[..., ::-1] if m.encoding == "rgb8" else img).copy()

    from rclpy.qos import qos_profile_sensor_data
    io.n.create_subscription(JointState, "/controller_manager/joint_states", on_meas, 10)   # all joints (12/20: the measured topic was silent)
    io.n.create_subscription(Image, "/depth_cam/rgb/image_raw", on_rgb, qos_profile_sensor_data)
    out(step="ready", subscribers=io.ready())

    t0 = time.time()
    while len(meas) < len(ARM) and time.time() - t0 < 10.0:
        io.spin(0.1)
    if len(meas) < len(ARM):
        out(step="start", ok=False, why=f"measured only {sorted(meas)}")
        return 1
    start = servos.pulses([meas[n] for n in ARM])
    p0 = start[int(j1["id"])]
    out(step="start", ok=True, pulses=start)
    if a.dry:
        bgr = None
        end = time.time() + 3.0
        while bgr is None and time.time() < end:
            io.spin(0.05)
            bgr = pic.get("bgr")
        r = yolo(bgr) if bgr is not None else None
        out(step="dry", picture=bgr is not None, seam=r is not None, conf=round(float(r.conf), 3) if r else None)
        return 0

    def picture(after):
        end = time.time() + 3.0
        while time.time() < end:
            io.spin(0.02)
            if pic.get("t", 0) > after:
                return pic["bgr"]
        return None

    def go(p, dur):
        io.send({int(j1["id"]): int(min(max(p, lo + 5), hi - 5))}, dur)

    p3 = start[int(j3["id"])]

    def go3(p, dur):
        io.send({int(j3["id"]): int(min(max(p, lo3 + 5), hi3 - 5))}, dur)

    found = 0
    try:
        if a.j3:
            go3(p3 + a.j3, 2.5)
            out(step="lean", joint3=p3 + a.j3)
        for k, off in enumerate(offs):
            go(p0 + off, a.move)
            io.spin(a.settle)
            bgr = picture(time.time())
            if bgr is None:
                out(step="look", k=k, off=off, ok=False, why="no colour picture")
                continue
            t1 = time.time()
            r = yolo(bgr)
            ms = int(1000 * (time.time() - t1))
            shot = bgr.copy()
            e = draw_seam(shot, r, f"off {off:+d}  {ms} ms")
            if r is not None:
                found += 1
            cv2.imwrite(os.path.join(a.shots, f"{k:02d}_{off:+04d}.jpg"), shot)
            out(step="look", k=k, off=off, joint1=p0 + off, ms=ms, seam=r is not None,
                conf=round(float(r.conf), 3) if r is not None else None,
                kconf_min=round(float(np.min(r.kconf)), 3) if r is not None else None,
                start=[int(v) for v in e.start] if e else None, start_cut=e.start_cut if e else None,
                end=[int(v) for v in e.end] if e else None, end_cut=e.end_cut if e else None)
    except KeyboardInterrupt:
        out(step="interrupted")
    finally:
        go(p0, 2.0)
        if a.j3:
            go3(p3, 2.5)
        out(step="end", back_to={"joint1": p0, "joint3": p3}, found=found, of=len(offs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
