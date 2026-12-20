#!/usr/bin/env python3
"""Save the arm camera's colour picture every --every seconds to --out (JPEG, file name = seconds since start)
while a weld runs, to see afterwards where it went right or wrong (12/20, user: "0.5초마다 카메라 캡쳐따면서
실제로 잘 되는지 어떤 부분 안되는지 실증"). Read only: subscribes to /depth_cam/rgb/image_raw, moves nothing.
Stops after --max_s or on SIGINT/SIGTERM. Run on the Jetson host (ROS env: zsh -ic):

    ssh J "zsh -ic 'python3 ~/rsp_ws/weld/cam_capture.py --out ~/rsp_ws/cap/NAME'"

Pictures can show people: they stay in data/ (git ignored), never in the repo or docs.
"""
import argparse
import os
import signal
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--max_s", type=float, default=900.0)
    ap.add_argument("--topic", default="/depth_cam/rgb/image_raw")
    ap.add_argument("--quality", type=int, default=80)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    n = rclpy.create_node("rsp_cam_capture")
    last = {"img": None}

    def cb(m):
        last["img"] = (time.time(), m)

    n.create_subscription(Image, a.topic, cb, qos_profile_sensor_data)
    stop = {"now": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.update(now=True))
    t0 = time.time()
    t_next, k, t_saved = t0, 0, 0.0
    while not stop["now"] and time.time() - t0 < a.max_s:
        rclpy.spin_once(n, timeout_sec=0.02)
        now = time.time()
        if now < t_next or last["img"] is None or last["img"][0] <= t_saved:
            continue
        t_img, m = last["img"]
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        if m.encoding.lower().startswith("rgb"):
            img = img[:, :, ::-1]
        cv2.imwrite(os.path.join(a.out, f"{t_img - t0:07.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        t_saved, k = t_img, k + 1
        t_next += a.every
        if t_next < now:
            t_next = now + a.every
    with open(os.path.join(a.out, "start.txt"), "w") as f:
        f.write(f"{t0:.3f}\n")
    print(f"saved {k} pictures to {a.out}", flush=True)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
