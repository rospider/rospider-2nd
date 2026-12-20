#!/usr/bin/env python3
"""Live view of the seam pose model on the arm camera: the colour picture with the YOLO keypoints and line drawn
on it, served as an MJPEG page at http://<jetson>:8090 (any browser). Reads the camera only; moves nothing.

Runs inside the `rsp` container or on the Jetson host (tools/jetson/seam_view.sh start / host).
In the container the model runs on the CPU (about 0.6 s a picture); on the host with --trt, in TensorRT FP16
(about 25 ms). The line updates as fast as the model runs while the picture under it is the newest one.
"""
from __future__ import annotations

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from rsp_arm.seam_yolo import SeamYolo, draw_seam

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>seam view</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif}img{display:block;margin:auto;max-width:100%;
max-height:100vh}</style></head><body><img src="/stream"></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/tmp/seamview/seam.onnx")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--trt", default="", help="TensorRT engine cache folder (TensorRT FP16 if onnxruntime has it)")
    a = ap.parse_args()

    yolo = SeamYolo(a.model, conf=a.conf, trt_cache=a.trt or None)
    print(f"model {a.model} on {yolo.provider}", flush=True)
    yolo(np.zeros((480, 640, 3), np.uint8))          # builds or loads the TensorRT engine before the page opens
    rclpy.init()
    node = rclpy.create_node("seam_view")
    st = {"img": None, "kp": None, "t_kp": 0.0, "ms": 0, "jpg": None}
    lock = threading.Lock()

    def on_rgb(m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == "rgb8":
            img = img[..., ::-1]
        with lock:
            st["img"] = img.copy()

    node.create_subscription(Image, "/depth_cam/rgb/image_raw", on_rgb, qos_profile_sensor_data)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def infer():
        while True:
            with lock:
                img = st["img"]
            if img is None:
                time.sleep(0.1)
                continue
            t0 = time.time()
            r = yolo(img)
            with lock:
                st["kp"], st["t_kp"], st["ms"] = r, time.time(), int(1000 * (time.time() - t0))

    def draw():
        while True:
            with lock:
                img, r, age, ms = st["img"], st["kp"], time.time() - st["t_kp"], st["ms"]
            if img is None:
                time.sleep(0.1)
                continue
            out = img.copy()
            eng = "TRT" if yolo.provider.startswith("Tensorrt") else yolo.provider[:3]
            draw_seam(out, r if (r is not None and age < 2.0) else None, f"{ms} ms {eng}")
            ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with lock:
                    st["jpg"] = jpg.tobytes()
            time.sleep(0.1)

    threading.Thread(target=infer, daemon=True).start()
    threading.Thread(target=draw, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(PAGE)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    with lock:
                        jpg = st["jpg"]
                    if jpg is not None:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

    print(f"seam view on port {a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
