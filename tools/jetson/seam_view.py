#!/usr/bin/env python3
"""Live view of the seam pose model on the arm camera: the colour picture with the YOLO keypoints and line drawn
on it, served as an MJPEG page at http://<jetson>:8090 (any browser). Reads the camera only; moves nothing.

Runs inside the `rsp` container or on the Jetson host (tools/jetson/seam_view.sh start / host).
In the container the model runs on the CPU (about 0.6 s a picture); on the host with --trt, in TensorRT FP16
(about 25 ms). The line updates as fast as the model runs while the picture under it is the newest one.

On only while welding (12/20, user: "용접 할때만 용접선 검출 키는 방식", both automatic and by a button): the model
runs only while one of two switches is on, otherwise the picture goes out undrawn and the GPU is idle.
  weld    the weld program (weld_follow.py) turns it on at its start and keeps it on with a call every few
          seconds; it goes off at the program's end, or by itself WELD_LEASE s after the last call (a killed program)
  manual  the dashboard's button (rsp_dashboard, POST /seam there), or --on at start; stays until turned off
  GET  /seam       {"on", "weld", "manual", "provider", "ms", "conf", "start_cut", "end_cut", "age"} (JSON)
  POST /seam       {"src": "weld"|"manual", "on": true|false}
  GET  /frame.jpg  the newest picture (drawn while on), 204 before the camera's first
  GET  /stream     the same as MJPEG; GET / a page showing it
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from rsp_arm.seam_yolo import SeamYolo, draw_seam, seam_ends

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>seam view</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif}img{display:block;margin:auto;max-width:100%;
max-height:100vh}</style></head><body><img src="/stream"></body></html>"""
WELD_LEASE = 10.0      # s: the weld switch goes off this long after the weld program's last call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/tmp/seamview/seam.onnx")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--trt", default="", help="TensorRT engine cache folder (TensorRT FP16 if onnxruntime has it)")
    ap.add_argument("--on", action="store_true", help="start with the manual switch on (detection always runs)")
    a = ap.parse_args()

    yolo = SeamYolo(a.model, conf=a.conf, trt_cache=a.trt or None)
    print(f"model {a.model} on {yolo.provider}", flush=True)
    yolo(np.zeros((480, 640, 3), np.uint8))          # builds or loads the TensorRT engine before the page opens
    rclpy.init()
    node = rclpy.create_node("seam_view")
    st = {"img": None, "kp": None, "t_kp": 0.0, "ms": 0, "jpg": None, "manual": a.on, "weld_until": 0.0}
    lock = threading.Lock()

    def is_on():                                      # call with the lock held
        return st["manual"] or time.monotonic() < st["weld_until"]

    def seam_state():
        with lock:
            on, kp, age, ms = is_on(), st["kp"], time.time() - st["t_kp"], st["ms"]
            weld, manual = time.monotonic() < st["weld_until"], st["manual"]
            h, w = st["img"].shape[:2] if st["img"] is not None else (0, 0)
        out = {"on": on, "weld": weld, "manual": manual, "provider": yolo.provider, "ms": ms if on else None,
               "conf": None, "start_cut": None, "end_cut": None, "age": None}
        if on and kp is not None and age < 2.0 and w:
            e = seam_ends(kp, w, h)
            out.update(conf=round(float(kp.conf), 2), start_cut=bool(e.start_cut), end_cut=bool(e.end_cut),
                       age=round(age, 2))
        return out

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
                img, on = st["img"], is_on()
                if not on:
                    st["kp"] = None
            if img is None or not on:
                time.sleep(0.1)
                continue
            t0 = time.time()
            r = yolo(img)
            with lock:
                st["kp"], st["t_kp"], st["ms"] = r, time.time(), int(1000 * (time.time() - t0))

    def draw():
        while True:
            with lock:
                img, r, age, ms, on = st["img"], st["kp"], time.time() - st["t_kp"], st["ms"], is_on()
            if img is None:
                time.sleep(0.1)
                continue
            out = img.copy()
            if on:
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

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/seam":
                self._send(404, b"not found", "text/plain")
                return
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}")
                src, on = str(d.get("src", "manual")), bool(d.get("on", True))
            except (ValueError, AttributeError):
                self._send(400, b"bad json", "text/plain")
                return
            if src not in ("weld", "manual"):
                self._send(400, b"src: weld or manual", "text/plain")
                return
            with lock:
                if src == "manual":
                    st["manual"] = on
                else:
                    st["weld_until"] = time.monotonic() + WELD_LEASE if on else 0.0
            print(f"{time.strftime('%H:%M:%S')} seam {src} {'on' if on else 'off'}", flush=True)
            self._send(200, json.dumps(seam_state()).encode(), "application/json")

        def do_GET(self):
            if self.path.startswith("/seam"):
                self._send(200, json.dumps(seam_state()).encode(), "application/json")
                return
            if self.path.startswith("/frame.jpg"):
                with lock:
                    jpg = st["jpg"]
                self._send(204, b"", "image/jpeg") if jpg is None else self._send(200, jpg, "image/jpeg")
                return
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
