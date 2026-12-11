#!/usr/bin/env python3
"""Mock-up server for the sidebar demo layout (design_alt/sidebar, 12/09, user: "목업 링크 테일스케일로 띄워봐").

Serves index.html with the same endpoints as dashboard_node.py, filled with made-up values, so the layout can be looked at
without the robot or ROS: GET /state, /camera.jpg, /depth.jpg; POST /cmd, /mode, /estop. Camera frames are Isaac site
frames (data/outputs/site/cam_*); the depth image is faked from them (rows lower in the picture = nearer). Some servos are
made hot or loaded so every state colour shows. Standard library + Pillow only.

    python3 mock_server.py [--port 8090] [--bind 0.0.0.0] [--frames DIR ...]
"""
import argparse
import io
import json
import math
import random
import threading
import time
from glob import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LEGS = ["LF", "LM", "LR", "RF", "RM", "RR"]
JOINTS = [f"{p}_{leg}_joint" for leg in LEGS for p in ("coxa", "femur", "tibla")] + [f"joint{i}" for i in range(1, 6)]
TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
         ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}
DEPTH_STOPS = ["#7a0403", "#e4460a", "#fbb938", "#a4fc3c", "#1ae4b6", "#4686fb", "#30123b"]   # near -> far, as the page's scale


def palette():
    rgb = [tuple(int(s[i:i + 2], 16) for i in (1, 3, 5)) for s in DEPTH_STOPS]
    out = []
    for v in range(256):
        x = v / 255 * (len(rgb) - 1)
        i = min(int(x), len(rgb) - 2)
        f = x - i
        out += [round(rgb[i][c] + (rgb[i + 1][c] - rgb[i][c]) * f) for c in range(3)]
    return out


def fake_depth(img):
    """Fake depth: far at the top, near at the bottom, wobbled by the picture's own shapes. 0 = near."""
    w, h = img.size
    grad = Image.linear_gradient("L").resize((w, h)).transpose(Image.FLIP_TOP_BOTTOM)
    lum = img.convert("L").filter(ImageFilter.GaussianBlur(6))
    d = Image.blend(grad, lum, 0.25).point(lambda v: min(255, int(v * 1.15)))
    p = d.convert("P")
    p.putpalette(palette())
    out = p.convert("RGB")
    # invalid band (too far / sky) as black, like the real camera's holes
    mask = grad.point(lambda v: 255 if v > 236 else 0)
    out.paste((0, 0, 0), mask=mask)
    return out


def load_frames(dirs):
    files = []
    for d in dirs:
        files += sorted(glob(str(Path(d) / "*.jpg")))
    if not files:
        raise SystemExit(f"no frames in {dirs}")
    cam, dep = [], []
    for f in files[:24]:
        im = Image.open(f).convert("RGB").resize((640, 400))
        b = io.BytesIO(); im.save(b, "JPEG", quality=82); cam.append(b.getvalue())
        b = io.BytesIO(); fake_depth(im).save(b, "JPEG", quality=82); dep.append(b.getvalue())
    return cam, dep


def scan_points(t):
    """A 2.8 x 2.4 m room, the robot off centre, a box ahead left. Angles 0..2pi counter-clockwise from the front."""
    walls = (1.6, -1.2, 1.0, -1.4)   # front x, back x, left y, right y
    box = (0.75, 0.38, 0.13)
    pts = []
    for k in range(0, 360, 1):
        a = math.radians(k)
        c, s = math.cos(a), math.sin(a)
        r = 9.0
        if c > 1e-6: r = min(r, walls[0] / c)
        if c < -1e-6: r = min(r, walls[1] / c)
        if s > 1e-6: r = min(r, walls[2] / s)
        if s < -1e-6: r = min(r, walls[3] / s)
        bx, by, br = box
        proj = bx * c + by * s
        perp2 = bx * bx + by * by - proj * proj
        if proj > 0 and perp2 < br * br:
            r = min(r, proj - math.sqrt(br * br - perp2))
        if 50 <= k <= 72 or 288 <= k <= 304:   # the robot's own legs, as the real lidar sees them (page ignores < 15 cm)
            r = 0.115
        r += random.gauss(0, 0.006)
        pts.append([round(a, 4), round(r, 3)])
    return pts


class Robot:
    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.mode, self.mode_t, self.after = "stand", time.time(), None
        self.estop = False
        self.cmd, self.cmd_t = [0.0, 0.0, 0.0], 0.0
        self.log = []
        self.say("dashboard on http://0.0.0.0:8090 (목업 · 가짜 데이터)")
        self.say("기본자세 도착")
        rnd = random.Random(7)
        self.base = {j: rnd.uniform(0.12, 0.42) for j in JOINTS}
        self.temp = {j: rnd.uniform(36, 50) for j in JOINTS}
        self.base["femur_RF_joint"] = 0.84          # one loaded joint (red)
        self.base["tibla_LM_joint"] = 0.58          # one medium (amber)
        self.temp["tibla_LF_joint"] = 62.0          # one warm servo (amber + alert)

    def say(self, text):
        self.log = (self.log + [[time.strftime("%H:%M:%S"), text]])[-60:]

    def tick(self):
        now = time.time()
        if self.after and now >= self.after[0]:
            self.mode = self.after[1]; self.mode_t = now; self.say(self.after[2]); self.after = None
        if now - self.cmd_t > 0.5: self.cmd = [0.0, 0.0, 0.0]

    def can(self):
        if self.estop:
            return {d: "비상 정지 중" for d in ("stand", "walk_flat", "walk_stairs", "torque_off")}
        ready = None if self.mode in ("stand", "walk_flat", "walk_stairs") else "먼저 기본자세"
        return {"stand": None, "walk_flat": ready, "walk_stairs": ready, "torque_off": None}

    def do(self, d):
        why = self.can().get(d, "모르는 명령")
        if why: return {"ok": False, "why": why}
        now = time.time()
        if d == "stand":
            if self.mode.startswith("walk"):
                self.mode, self.after = "settling", (now + 1.5, "stand", "기본자세 도착"); self.say("걸음 멈춤, 기본자세로")
            else:
                self.mode, self.after = "standing", (now + 5.0, "stand", "기본자세 도착"); self.say("기본자세로")
        elif d in ("walk_flat", "walk_stairs"):
            self.mode, self.after = d, None
            self.say(("평지 보행 (속도 상한 보통)" if d == "walk_flat" else "계단 보행 (속도 상한 낮음)"))
            self.say("walking policy ON")
        elif d == "torque_off":
            self.mode, self.after = "limp", None; self.say("토크 해제: 서보 힘 빠짐")
        self.mode_t = now
        return {"ok": True}

    def state(self):
        with self.lock:
            self.tick()
            now = time.time()
            t = now - self.t0
            walking = self.mode.startswith("walk")
            moving = walking and any(abs(v) > 1e-3 for v in self.cmd)
            v = max(10.3, 11.62 - t * 0.00035)
            pct = round(100 * max(0.0, min(1.0, (v - 10.2) / 2.4)))
            amp = 2.8 if moving else 0.6
            joints = []
            for j in JOINTS:
                ph = hash(j) % 100 / 15.0
                if self.mode == "limp":
                    load = 0.03
                else:
                    load = self.base[j] + (0.12 * math.sin(t * 3.1 + ph) if moving else 0.03 * math.sin(t * 0.7 + ph))
                load = round(max(0.0, min(1.0, load)), 2)
                temp = round(self.temp[j] + 0.4 * math.sin(t / 30 + ph), 1)
                joints.append({"name": j, "target": 0.0, "pos": 0.0, "effort": None, "err": None, "temp": temp,
                               "volt": round(v, 1), "load": load, "heat": None})
            return {
                "battery": {"v": round(v, 2), "pct": pct},
                "imu": {"roll": round(amp * math.sin(t * 2.3) + 1.5, 1), "pitch": round(0.6 * amp * math.sin(t * 1.7), 1), "yaw": 0.0},
                "source": "teleop" if moving else "none",
                "estop": self.estop, "cmd_sent": self.cmd, "joints": joints,
                "age": {"imu": 0.03, "joints": 0.04, "source": 0.2, "scan": 0.05, "battery": 0.4},
                "camera_age": 0.05, "depth_age": 0.08,
                "depth": {"centre_m": round(1.15 + 0.25 * math.sin(t / 4), 2), "nearest_m": round(0.52 + 0.06 * math.sin(t / 3), 2),
                          "valid_pct": 91.4},
                "depth_range": [0.25, 3.0], "limits": [-0.10, 0.18, 0.08, 0.5], "polling": True,
                "scan": {"pts": scan_points(t)},
                "log": self.log[-30:],
                "ctl": {"mode": self.mode, "can": self.can(), "policy": "policy_r1n", "armed": True, "stand_s": 5.0},
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--frames", nargs="*", default=[str(REPO / "data/outputs/site/cam_s4_deck3")])
    a = ap.parse_args()
    cam, dep = load_frames(a.frames)
    robot = Robot()
    page = HERE / "index.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def _send(self, code, body, ctype, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            p = self.path.split("?")[0]
            i = int(time.time() * 1.5) % len(cam)
            if p.startswith("/assets/"):
                f = (HERE / p.lstrip("/")).resolve()
                if not f.is_file() or (HERE / "assets") not in f.parents:
                    return self._send(404, b"not found", "text/plain")
                ctype = TYPES.get(f.suffix, "application/octet-stream")
                return self._send(200, f.read_bytes(), ctype, cache=f.suffix == ".woff2")
            if p in ("/", "/demo", "/index.html"):
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")   # read each time: edits show on reload
            elif p == "/state":
                self._json(200, robot.state())
            elif p == "/camera.jpg":
                self._send(200, cam[i], "image/jpeg")
            elif p == "/depth.jpg":
                self._send(200, dep[i], "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(400, {"ok": False, "why": "JSON이 아님"})
            p = self.path.split("?")[0]
            with robot.lock:
                robot.tick()
                if p == "/mode":
                    return self._json(200, robot.do(body.get("do", "")))
                if p == "/estop":
                    on = bool(body.get("on"))
                    if on and not robot.estop:
                        robot.estop, robot.mode, robot.after = True, "limp", None; robot.say("EMERGENCY STOP: torque off")
                    elif not on and robot.estop:
                        robot.estop = False; robot.say("emergency stop released")
                    return self._json(200, {"ok": True})
                if p == "/cmd":
                    if robot.estop or not robot.mode.startswith("walk"):
                        return self._json(409, {"ok": False, "why": "보행 꺼짐"})
                    robot.cmd = [float(body.get(k, 0.0)) for k in ("vx", "vy", "wz")]
                    robot.cmd_t = time.time()
                    return self._json(200, {"ok": True})
            self._send(404, b"not found", "text/plain")

    srv = ThreadingHTTPServer((a.bind, a.port), H)
    print(f"mock-up on http://{a.bind}:{a.port}  ({len(cam)} frames)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
