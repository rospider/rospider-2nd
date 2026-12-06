"""A stand-in for the ROSpider controller board on a pseudo terminal, for testing rsp_hw on the PC.

  ros2 run rsp_hw fake_board --link /tmp/rsp_fake_rrc [--missing 7,24] [--reply_ms 2.5]
  ros2 run rsp_hw hw --ros-args -p device:=/tmp/rsp_fake_rrc

It speaks the board's protocol (protocol.py): servos 1..24 move linearly to the commanded pulse over the
commanded duration (no faster than `max_pulse_per_s`), answer reads after `reply_ms` (missing ids never
answer), report voltage and temperature; IMU frames (level, at rest, small noise) at `imu_hz`, battery
every second. It knows nothing of the real bus timing: that is measured on the robot.
"""
from __future__ import annotations

import argparse
import os
import random
import select
import threading
import time
import tty

from . import protocol as P


class FakeServo:
    def __init__(self, pulse: float = 500.0):
        self.start = self.target = pulse
        self.t0 = self.t1 = 0.0
        self.torque = True

    def position(self, now: float) -> float:
        if now >= self.t1 or self.t1 <= self.t0:
            return self.target
        return self.start + (self.target - self.start) * (now - self.t0) / (self.t1 - self.t0)

    def move(self, now: float, pulse: float, ms: int, max_rate: float):
        self.start = self.position(now)
        self.target = float(pulse)
        dur = max(ms / 1000.0, abs(self.target - self.start) / max_rate)
        self.t0, self.t1 = now, now + dur


class FakeBoard:
    def __init__(self, missing=(), reply_ms: float = 2.5, imu_hz: float = 100.0, battery_mv: int = 11800,
                 max_pulse_per_s: float = 1400.0, start_pulses: dict | None = None, seed: int = 0):
        self.master, slave = os.openpty()
        tty.setraw(self.master)
        tty.setraw(slave)
        self.slave_path = os.ttyname(slave)
        self._slave = slave                   # keep one end open so the pty survives reconnects
        self.missing = set(missing)
        self.reply_s = reply_ms / 1000.0
        self.imu_dt = 1.0 / imu_hz if imu_hz > 0 else 0.0
        self.battery_mv = battery_mv
        self.max_rate = max_pulse_per_s
        self.servos = {i: FakeServo((start_pulses or {}).get(i, 500.0)) for i in range(1, 25)}
        self.temps = {i: 38 + (i % 5) for i in range(1, 25)}
        self.decoder = P.Decoder()
        self.log = []                         # host commands as parsed, for tests
        self.rng = random.Random(seed)
        self.gamepad = None                   # (buttons, hat, lx, ly, rx, ry) sent every 50 ms when set
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._out = []                        # (time due, bytes)
        self._thread = threading.Thread(target=self._run, name="fake_board", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        for fd in (self.master, self._slave):
            try:
                os.close(fd)
            except OSError:
                pass

    def position(self, sid: int) -> float:
        return self.servos[sid].position(time.monotonic())

    def _queue(self, due: float, data: bytes):
        with self._lock:
            self._out.append((due, data))

    def _handle(self, now: float, payload: bytes):
        cmd = P.parse_host_servo(payload)
        if cmd is None:
            self.log.append(("bad", payload.hex()))
            return
        self.log.append((now,) + cmd)
        kind = cmd[0]
        if kind == "move":
            for sid, pulse in cmd[2]:
                if sid in self.servos and sid not in self.missing and self.servos[sid].torque:
                    self.servos[sid].move(now, pulse, cmd[1], self.max_rate)
        elif kind == "stop":
            for sid in cmd[1]:
                if sid in self.servos:
                    s = self.servos[sid]
                    s.start = s.target = s.position(now)
                    s.t0 = s.t1 = now
        elif kind == "torque":
            if cmd[1] in self.servos:
                self.servos[cmd[1]].torque = cmd[2]
        elif kind == "read":
            c, sid = cmd[1], cmd[2]
            if sid in self.missing or sid not in self.servos:
                return
            s = self.servos[sid]
            value = {
                0x05: lambda: (int(round(s.position(now))),),
                0x07: lambda: (self.battery_mv - 60 + self.rng.randint(-20, 20),),
                0x09: lambda: (self.temps[sid],),
                0x0D: lambda: (1 if s.torque else 0,),
                0x12: lambda: (sid,),
                0x22: lambda: (0,),
                0x32: lambda: (0, 1000),
                0x36: lambda: (4500, 14500),
                0x3A: lambda: (85,),
            }[c]()
            self._queue(now + self.reply_s, P.reply(sid, c, value))

    def _run(self):
        next_imu = next_bat = next_pad = time.monotonic()
        while not self._stop.is_set():
            r, _, _ = select.select([self.master], [], [], 0.001)
            now = time.monotonic()
            if r:
                try:
                    data = os.read(self.master, 4096)
                except OSError:
                    data = b""
                for func, payload in self.decoder.feed(data):
                    if func == P.Func.BUS_SERVO:
                        self._handle(now, payload)
                    else:
                        self.log.append((now, "func", func, payload.hex()))
            if self.imu_dt and now >= next_imu:
                n = lambda s: self.rng.gauss(0.0, s)       # noqa: E731
                self._queue(now, P.imu_frame((n(0.003), n(0.003), 1.0 + n(0.003)), (n(0.15), n(0.15), n(0.15))))
                next_imu += self.imu_dt
            if now >= next_bat:
                self._queue(now, P.battery_frame(self.battery_mv))
                next_bat += 1.0
            if self.gamepad is not None and now >= next_pad:
                self._queue(now, P.gamepad_frame(*self.gamepad))
                next_pad = now + 0.05
            with self._lock:
                due = [d for d in self._out if d[0] <= now]
                self._out = [d for d in self._out if d[0] > now]
            for _, data in sorted(due, key=lambda d: d[0]):
                try:
                    os.write(self.master, data)
                except OSError:
                    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", default="/tmp/rsp_fake_rrc", help="symlink to the board's end of the pty")
    ap.add_argument("--missing", default="", help="servo ids that never answer, e.g. 7,24")
    ap.add_argument("--reply_ms", type=float, default=2.5)
    ap.add_argument("--imu_hz", type=float, default=100.0)
    ap.add_argument("--battery_mv", type=int, default=11800)
    a, _ = ap.parse_known_args()
    fb = FakeBoard(missing=[int(x) for x in a.missing.split(",") if x], reply_ms=a.reply_ms, imu_hz=a.imu_hz,
                   battery_mv=a.battery_mv).start()
    try:
        os.unlink(a.link)
    except FileNotFoundError:
        pass
    os.symlink(fb.slave_path, a.link)
    print(f"fake board on {fb.slave_path} (link {a.link}); missing {sorted(fb.missing)}", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        fb.stop()
        try:
            os.unlink(a.link)
        except OSError:
            pass


if __name__ == "__main__":
    main()
