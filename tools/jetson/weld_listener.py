#!/usr/bin/env python3
"""The page's 용접 시작 button, host side: runs choi's weld_run.py through weld_ros.py when the dashboard asks.

    python3 weld_listener.py [--port 8092] [--deploy ~/deploy] [--log-root ~/rsp_ws/run]

Runs on the Jetson host next to the rsp container, in the same ROS shell as weld_ros.py (12/21, user:
"용접 시작 버튼하나 넣어줘 보행 옆에"):
    source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10
    nohup python3 ~/rsp_ws/tools/jetson/weld_listener.py > ~/rsp_ws/run/weld_listener.log 2>&1 &

Why on the host and not in the container: weld_run.py needs choi's ~/deploy, its Python packages and the host's
camera topics, and weld_ros.py is written and checked for the host (docs/integration/mission-1221.md). The
container shares the host's network, so the dashboard reaches this on 127.0.0.1 like the seam viewer (8090);
nothing in the container's docker run changes.

Listens on 127.0.0.1 only. The dashboard checks the robot (not walking, no e-stop) before it calls here.
  GET  /weld        {running, rc, started, log, pid}
  POST /weld/start  starts weld_ros.py --deploy D -- <mission.py WELD_ARGS> --yes   (409 + why if refused)
  POST /weld/stop   SIGINT to the run (the page's e-stop also stops it through rosboard's /rsp/stop)
--yes: the page's confirm ("레이저가 켜집니다 ...") stands in for weld_run's two terminal y questions; stdin is
/dev/null, so a question that is still asked reads EOF and weld_run stops instead of hanging.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mission import WELD_ARGS  # noqa: E402  (README_weld.md 0 + --armed --stay-standing, one place)


class Runner:
    def __init__(self, deploy: str, log_root: str):
        self.deploy, self.log_root = deploy, log_root
        self.lock = threading.Lock()
        self.proc = None
        self.st = {"running": False, "rc": None, "started": None, "log": None, "pid": None}

    def args(self) -> list:
        a = shlex.split(WELD_ARGS)
        for must in ("--armed", "--stay-standing", "--yes"):
            if must not in a:
                a.append(must)
        return a

    def problem(self, a: list) -> str | None:
        if not os.path.isfile(os.path.join(self.deploy, "weld_run.py")):
            return f"weld_run.py 없음: {self.deploy} (rospider-rl rl/deploy 를 ~/deploy 로 복사)"
        pol = a[a.index("--policy") + 1] if "--policy" in a else None
        if pol and not os.path.isfile(os.path.join(self.deploy, pol)):
            return f"정책 파일 없음: {os.path.join(self.deploy, pol)}"
        return None

    def start(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return False, "이미 용접 중"
            a = self.args()
            why = self.problem(a)
            if why:
                return False, why
            os.makedirs(self.log_root, exist_ok=True)
            log = os.path.join(self.log_root, f"weld_{datetime.datetime.now():%Y%m%d_%H%M%S}.log")
            cmd = [sys.executable, "-u", os.path.join(HERE, "weld_ros.py"), "--deploy", self.deploy, "--"] + a
            f = open(log, "w")
            f.write("$ " + shlex.join(cmd) + "\n")
            f.flush()
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                         cwd=self.deploy, env=dict(os.environ, PYTHONUNBUFFERED="1"))
            f.close()
            self.st = {"running": True, "rc": None, "started": time.time(), "log": log, "pid": self.proc.pid}
            threading.Thread(target=self._wait, args=(self.proc,), daemon=True).start()
            return True, None

    def _wait(self, p):
        rc = p.wait()
        with self.lock:
            if p is self.proc:
                self.st = dict(self.st, running=False, rc=rc)

    def stop(self) -> bool:
        with self.lock:
            p = self.proc
        if p is None or p.poll() is not None:
            return False
        p.send_signal(signal.SIGINT)
        return True

    def state(self) -> dict:
        with self.lock:
            return dict(self.st)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--deploy", default=os.environ.get("WELD_DEPLOY", os.path.expanduser("~/deploy")))
    ap.add_argument("--log-root", default=os.path.expanduser("~/rsp_ws/run"))
    a = ap.parse_args()
    run = Runner(a.deploy, a.log_root)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/weld"):
                self._send(200, run.state())
            else:
                self._send(404, {"ok": False})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
            if self.path == "/weld/start":
                ok, why = run.start()
                self._send(200 if ok else 409, {"ok": ok, "why": why, "weld": run.state()})
            elif self.path == "/weld/stop":
                self._send(200, {"ok": run.stop(), "weld": run.state()})
            else:
                self._send(404, {"ok": False})

    srv = ThreadingHTTPServer((a.bind, a.port), H)
    print(f"[weld_listener] http://{a.bind}:{a.port}  deploy {a.deploy}  logs {a.log_root}/weld_<time>.log", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        run.stop()


if __name__ == "__main__":
    main()
