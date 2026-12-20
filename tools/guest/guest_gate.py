#!/usr/bin/env python3
"""ROSpider guest gate (12/20, user: "QR로 다른 사람이 접속해서 이용해볼 수 있는 경험").

Runs on the Mac mini, between a Cloudflare tunnel (public https) and the robot's dashboard (over Tailscale).

Visitors
  * get in with the QR (https://<host>/?k=<key>) and/or the 4-digit code the presenter shows
    (presenter's choice on /admin: "코드 필요" on = everyone types the current code, QR or not)
  * optionally wait for the presenter's 승인 ("승인 필요" on /admin)
  * drive one at a time (the "seat"): whoever pushes the stick first; 4 s without input frees it.
    No time limit (user 12/20: 60초 제한은 굳이 넣지 말 것) - the presenter can take the seat back.
  * speed is clamped here to GUEST_SCALE of the robot's limits, no sideways, no mode changes,
    anyone may press 비상 정지, only the presenter releases it
Presenter
  * /admin?a=<admin key>: code (big), new code, 코드 필요 / 승인 필요 toggles, visitor list with
    승인 / 끊기, 모두 끊기, 조종권 회수, 비상 정지 / 해제
Stop this process (or the tunnel) and the public address is dead; the robot's own page is untouched.

  python3 guest_gate.py --upstream http://100.109.14.82:8080 --port 8787 --key <qr key> --admin-key <admin key>
"""
import argparse
import hmac
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
IDLE_S = 4.0           # no stick input this long -> seat is free
GUEST_SCALE = 0.4      # = speed step 1 on the operator page
WALKS = {"walk_flat", "walk_stairs", "walk_gait"}
SEEN_S = 5.0           # a visitor polling /state within this is "connected"
CK = "Path=/; Max-Age=43200; HttpOnly; SameSite=Lax; Secure"


def new_code():
    return f"{secrets.randbelow(10000):04d}"


class Hub:
    """Visitors, the seat, settings. One lock for all of it (tiny, rare contention)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.visitors = {}            # vid -> dict(n, dev, ip, joined, seen, status: ok|pending|kicked, drove)
        self.count = 0
        self.who = None               # vid holding the seat
        self.last = 0.0
        self.code = new_code()
        self.need_code = True
        self.need_ok = False
        self.bad = {}                 # ip -> [wrong count, locked until]
        self.bad_all = []             # times of wrong codes (all ips)

    # ---------- visitors ----------
    def add(self, ip, ua):
        with self.lock:
            self.count += 1
            vid = secrets.token_urlsafe(12)
            dev = "iPhone" if "iPhone" in ua else "iPad" if "iPad" in ua else "Android" if "Android" in ua else "PC" if ua else "?"
            self.visitors[vid] = {"n": self.count, "dev": dev, "ip": ip, "joined": time.time(), "seen": time.time(),
                                  "status": "pending" if self.need_ok else "ok", "drove": 0.0}
            return vid

    def get(self, vid):
        return self.visitors.get(vid) if vid else None

    def wrong(self, ip):
        """A reason string if this ip (or everyone) must wait before trying a code again, else None."""
        now = time.time()
        with self.lock:
            self.bad_all = [t for t in self.bad_all if now - t < 60]
            _, until = self.bad.get(ip, [0, 0])
            if until > now:
                return f"{int(until - now) + 1}초 뒤에 다시 해 주세요"
            if len(self.bad_all) >= 30:
                return "잠시 뒤에 다시 해 주세요"
            return None

    def note_wrong(self, ip):
        now = time.time()
        with self.lock:
            self.bad_all.append(now)
            c, until = self.bad.get(ip, [0, 0])
            c += 1
            self.bad[ip] = [0, now + 120] if c >= 5 else [c, until]

    # ---------- seat ----------
    def _expire(self, now):
        if self.who and (now - self.last > IDLE_S or self.visitors.get(self.who, {}).get("status") != "ok"):
            self.who = None

    def take(self, vid, now):
        with self.lock:
            self._expire(now)
            if self.who == vid:
                self.visitors[vid]["drove"] += now - self.last
                self.last = now
                return True
            if self.who is None:
                self.who, self.last = vid, now
                return True
            return False

    def touch_zero(self, vid, now):
        with self.lock:
            if self.who == vid:
                self.last = now
                return True
            return False

    def release(self, vid=None):
        with self.lock:
            if vid is None or self.who == vid:
                self.who = None

    def info(self, vid, now):
        with self.lock:
            self._expire(now)
            v = self.visitors[vid]
            v["seen"] = now
            waiting = sum(1 for k, o in self.visitors.items()
                          if k not in (self.who, vid) and o["status"] == "ok" and now - o["seen"] < SEEN_S)
            return {"name": f"방문자 {v['n']}", "status": v["status"],
                    "kicked": v["status"] == "kicked", "pending": v["status"] == "pending",
                    "driver": self.who == vid, "busy": self.who is not None and self.who != vid,
                    "waiting": waiting}

    # ---------- admin ----------
    def snapshot(self):
        now = time.time()
        with self.lock:
            self._expire(now)
            rows = []
            for vid, v in sorted(self.visitors.items(), key=lambda kv: -kv[1]["n"]):
                online = now - v["seen"] < SEEN_S
                if not online and now - v["seen"] > 600:
                    continue
                rows.append({"id": vid[:8], "name": f"방문자 {v['n']}", "dev": v["dev"], "status": v["status"],
                             "online": online, "driver": self.who == vid, "ago": round(now - v["seen"]),
                             "drove": round(v["drove"])})
            return {"code": self.code, "need_code": self.need_code, "need_ok": self.need_ok,
                    "driver": f"방문자 {self.visitors[self.who]['n']}" if self.who else None,
                    "online": sum(1 for r in rows if r["online"] and r["status"] != "kicked"),
                    "pending": sum(1 for r in rows if r["online"] and r["status"] == "pending"),
                    "visitors": rows[:60]}

    def find(self, short):
        return next((k for k in self.visitors if k[:8] == short), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://100.109.14.82:8080")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--key", required=True, help="the QR carries ?k=<key>")
    ap.add_argument("--admin-key", required=True, help="/admin?a=<admin key> for the presenter")
    ap.add_argument("--page", default=str(HERE.parent / "web" / "mobile.html"))
    ap.add_argument("--admin-page", default=str(HERE / "admin.html"))
    ap.add_argument("--insecure-cookies", action="store_true", help="local tests over plain http")
    a = ap.parse_args()
    up = a.upstream.rstrip("/")
    hub = Hub()
    ck = CK.replace("; Secure", "") if a.insecure_cookies else CK

    def page():
        html = Path(a.page).read_text(encoding="utf-8")
        return html.replace("<script>", "<script>window.RSP_GUEST = true;</script>\n<script>", 1).encode()

    def upstream(method, path, body=None, timeout=2.0):
        req = urllib.request.Request(up + path, data=body, method=method,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(), r.headers.get("Content-Type", "application/octet-stream")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("Content-Type", "application/json")
        except Exception:
            return 502, json.dumps({"ok": False, "why": "로봇 연결 안 됨"}, ensure_ascii=False).encode(), "application/json"

    # Many visitors watch at once: /state and /camera.jpg are fetched from the robot at most every
    # 0.2 s / 0.25 s and shared, so the Jetson's load stays the same however many phones are open.
    cache, cache_lock = {}, {"/state": threading.Lock(), "/camera.jpg": threading.Lock()}
    TTL = {"/state": 0.2, "/camera.jpg": 0.25}

    def cached(path, timeout):
        with cache_lock[path]:
            hit = cache.get(path)
            if hit and time.time() - hit[0] < TTL[path]:
                return hit[1]
            res = upstream("GET", path, timeout=timeout)
            cache[path] = (time.time(), res)
            return res

    def shell(body):
        return ("<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
                "<title>ROSpider 체험</title><body style='margin:0;font:18px system-ui,-apple-system,sans-serif;background:#0f1115;"
                "color:#e8eaf0;display:grid;place-items:center;min-height:100vh;text-align:center'>" + body).encode()

    def code_page(msg=""):
        return shell(
            "<form method=post action=/join style='display:grid;gap:16px;padding:24px'>"
            "<div style='font-size:22px;font-weight:700'>ROSpider 직접 조종해 보기</div>"
            "<div style='color:#9aa3b2'>진행자 화면의 4자리 코드를 입력해 주세요</div>"
            "<input name=code inputmode=numeric pattern='[0-9]*' maxlength=4 autocomplete=one-time-code autofocus required "
            "style='font:700 40px ui-monospace,monospace;letter-spacing:14px;text-align:center;width:220px;margin:auto;"
            "padding:10px;border-radius:14px;border:1px solid #333a48;background:#171b23;color:#fff'>"
            "<button style='font:600 18px system-ui;padding:14px;border-radius:14px;border:0;background:#3d7bff;color:#fff'>입장</button>"
            + (f"<div style='color:#ff6b6b'>{msg}</div>" if msg else "") + "</form>")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def _send(self, code, body, ctype, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or []):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj, extra=None):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", extra)

        def _redirect(self, where, cookies=()):
            self._send(302, b"", "text/plain", [("Location", where)] + [("Set-Cookie", c) for c in cookies])

        def _cookie(self, name):
            c = SimpleCookie(self.headers.get("Cookie", ""))
            return c[name].value if name in c else None

        def _ip(self):
            return self.headers.get("CF-Connecting-IP") or self.client_address[0]

        def _vid(self):
            vid = self._cookie("rsp_v")
            return vid if hub.get(vid) else None

        def _admin(self):
            t = self._cookie("rsp_a")
            return bool(t) and hmac.compare_digest(t, a.admin_key)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(min(n, 4096)) if n else b""

        def _enter(self):
            vid = hub.add(self._ip(), self.headers.get("User-Agent", ""))
            self._redirect("/m", [f"rsp_v={vid}; {ck}"])

        # ------------------------------------------------------------------ GET
        def do_GET(self):
            u = urlsplit(self.path)
            p, q = u.path, parse_qs(u.query)
            if p == "/admin":
                if q.get("a", [""])[0] and hmac.compare_digest(q["a"][0], a.admin_key):
                    return self._redirect("/admin", [f"rsp_a={a.admin_key}; {ck}"])
                if not self._admin():
                    return self._send(403, shell("관리자 주소가 아니에요."), "text/html; charset=utf-8")
                return self._send(200, Path(a.admin_page).read_bytes(), "text/html; charset=utf-8")
            if p == "/admin/api":
                if not self._admin():
                    return self._json(403, {"ok": False})
                s = hub.snapshot()
                code, body, _ = cached("/state", 2.0)
                try:
                    r = json.loads(body) if code == 200 else {}
                    s["robot"] = {"mode": r["ctl"]["mode"], "estop": r["estop"], "battery": r.get("battery")}
                except Exception:
                    s["robot"] = None
                return self._json(200, s)
            if p in ("/", "/m"):
                vid = self._vid()
                if vid:
                    if p == "/":
                        return self._redirect("/m")
                    return self._send(200, page(), "text/html; charset=utf-8")
                qr = q.get("k", [""])[0]
                if qr and hmac.compare_digest(qr, a.key) and not hub.need_code:
                    return self._enter()
                return self._send(200, code_page(), "text/html; charset=utf-8")
            vid = self._vid()
            if not vid:
                return self._json(403, {"ok": False, "why": "다시 입장해 주세요"})
            v = hub.get(vid)
            if p == "/state":
                code, body, ctype = cached("/state", 2.0)
                if code == 200:
                    try:
                        s = json.loads(body)
                        s["guest"] = hub.info(vid, time.time())
                        return self._json(200, s)
                    except ValueError:
                        pass
                return self._send(code, body, ctype)
            if v["status"] == "kicked":
                return self._json(403, {"ok": False, "why": "진행자가 연결을 끊었어요"})
            if p == "/camera.jpg":
                code, body, ctype = cached("/camera.jpg", 3.0)
                return self._send(code, body, ctype)
            if p.startswith("/assets/fonts/"):
                code, body, ctype = upstream("GET", p, timeout=5.0)
                return self._send(code, body, ctype, [("Cache-Control", "max-age=86400")] if code == 200 else None)
            self._json(404, {"ok": False})

        # ------------------------------------------------------------------ POST
        def do_POST(self):
            p = urlsplit(self.path).path
            raw = self._body()
            if p == "/join":
                ip = self._ip()
                wait = hub.wrong(ip)
                if wait:
                    return self._send(429, code_page(wait), "text/html; charset=utf-8")
                got = parse_qs(raw.decode("utf-8", "replace")).get("code", [""])[0].strip()
                if re.fullmatch(r"\d{4}", got) and hmac.compare_digest(got, hub.code):
                    return self._enter()
                hub.note_wrong(ip)
                return self._send(403, code_page("코드가 맞지 않아요"), "text/html; charset=utf-8")
            try:
                d = json.loads(raw or b"{}")
            except ValueError:
                return self._json(400, {"ok": False})
            if p == "/admin/api":
                return self._admin_op(d)
            vid = self._vid()
            if not vid:
                return self._json(403, {"ok": False, "why": "다시 입장해 주세요"})
            v = hub.get(vid)
            if p == "/estop":
                if d.get("on") is True:           # anyone may stop, even a kicked or waiting visitor
                    hub.release(vid)
                    code, body, ctype = upstream("POST", "/estop", b'{"on": true}')
                    return self._send(code, body, ctype)
                return self._json(403, {"ok": False, "why": "정지 해제는 진행자가 해요"})
            if v["status"] == "kicked":
                return self._json(403, {"ok": False, "why": "진행자가 연결을 끊었어요"})
            if v["status"] == "pending":
                return self._json(409, {"ok": False, "why": "진행자 승인을 기다리는 중이에요"})
            if p == "/mode":
                return self._json(403, {"ok": False, "why": "모드는 진행자가 바꿔요"})
            if p == "/cmd":
                try:
                    vx, wz = float(d.get("vx", 0)), float(d.get("wz", 0))
                except (TypeError, ValueError):
                    return self._json(400, {"ok": False})
                now = time.time()
                if vx == 0 and wz == 0:
                    # a zero from the current driver always goes through (letting go = stop)
                    if hub.touch_zero(vid, now):
                        code, body, ctype = upstream("POST", "/cmd", b'{"vx": 0, "vy": 0, "wz": 0}')
                        return self._send(code, body, ctype)
                    return self._json(200, {"ok": True})
                if not hub.take(vid, now):
                    return self._json(409, {"ok": False, "why": "다른 사람이 조종 중이에요"})
                code, body, ctype = cached("/state", 1.0)
                try:
                    s = json.loads(body)
                    lo, hi, _, w = s["limits"]
                    if s.get("estop") or s["ctl"]["mode"] not in WALKS:
                        return self._json(409, {"ok": False, "why": "지금은 걸을 수 없어요"})
                except Exception:
                    return self._json(502, {"ok": False, "why": "로봇 상태를 못 읽었어요"})
                vx = max(lo * GUEST_SCALE, min(hi * GUEST_SCALE, vx))
                wz = max(-w * GUEST_SCALE, min(w * GUEST_SCALE, wz))
                code, body, ctype = upstream("POST", "/cmd", json.dumps({"vx": round(vx, 3), "vy": 0, "wz": round(wz, 3)}).encode())
                return self._send(code, body, ctype)
            self._json(404, {"ok": False})

        def _admin_op(self, d):
            if not self._admin():
                return self._json(403, {"ok": False})
            op = d.get("op")
            stop_robot = False
            with hub.lock:
                if op == "new_code":
                    hub.code = new_code()
                elif op == "set":
                    if "need_code" in d:
                        hub.need_code = bool(d["need_code"])
                    if "need_ok" in d:
                        hub.need_ok = bool(d["need_ok"])
                elif op in ("approve", "kick", "unkick"):
                    vid = hub.find(str(d.get("id", "")))
                    if not vid:
                        return self._json(404, {"ok": False})
                    hub.visitors[vid]["status"] = "kicked" if op == "kick" else "ok"
                    if op == "kick" and hub.who == vid:
                        hub.who, stop_robot = None, True
                elif op == "approve_all":
                    for v in hub.visitors.values():
                        if v["status"] == "pending":
                            v["status"] = "ok"
                elif op == "kick_all":
                    for v in hub.visitors.values():
                        v["status"] = "kicked"
                    stop_robot = hub.who is not None
                    hub.who = None
                elif op == "take_seat":
                    stop_robot = hub.who is not None
                    hub.who = None
                elif op not in ("estop", "release"):
                    return self._json(400, {"ok": False})
            if stop_robot:
                upstream("POST", "/cmd", b'{"vx": 0, "vy": 0, "wz": 0}')
            if op == "estop":
                code, body, ctype = upstream("POST", "/estop", b'{"on": true}')
                return self._send(code, body, ctype)
            if op == "release":
                code, body, ctype = upstream("POST", "/estop", b'{"on": false}')
                return self._send(code, body, ctype)
            return self._json(200, {"ok": True})

    ThreadingHTTPServer.request_queue_size = 128   # many phones scanning the QR at once
    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer((a.bind, a.port), H)
    print(f"guest gate on http://{a.bind}:{a.port} -> {up}  (speed x{GUEST_SCALE}, code {'on' if hub.need_code else 'off'})", flush=True)

    def report():
        while True:
            time.sleep(300)
            s = hub.snapshot()
            print(time.strftime("%H:%M"), "visitors", hub.count, "online", s["online"], flush=True)
    threading.Thread(target=report, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
