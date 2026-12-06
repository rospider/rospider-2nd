"""The controller board over its serial port, without ROS: a reader thread that never stops on bad
input, servo reads that give up after a timeout, and writes under one lock.

What it fixes against the vendor SDK (final-plan.md 5; read in local/reference, 12/05):
  - a servo read that gets no answer waits for ever there (queue get without timeout), and every
    later read waits behind it; here a read returns None after `timeout`.
  - an answer to an earlier, timed-out read could be taken as the answer to the next read; here a
    reply must match the id and the command asked for.
  - the board's other frames (IMU, battery, gamepad) go to callbacks with the time they arrived.

Port: termios, 1 Mbaud 8N1 raw, DTR and RTS cleared right after opening as the vendor does (the board
may take them as a reset line). No pyserial needed. Any object with read(n) / write(bytes) also works
(tests).
"""
from __future__ import annotations

import errno
import fcntl
import os
import select
import struct
import termios
import threading
import time
from collections import Counter
from typing import Callable

from . import protocol as P


class SerialPort:
    def __init__(self, device: str, baud: int = 1_000_000):
        speed = getattr(termios, f"B{baud}", None)
        if speed is None:
            raise ValueError(f"baud {baud} not supported by termios")
        self.fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            for bit in (termios.TIOCM_DTR, termios.TIOCM_RTS):
                try:
                    fcntl.ioctl(self.fd, termios.TIOCMBIC, struct.pack("I", bit))
                except OSError as e:
                    if e.errno not in (errno.EINVAL, errno.ENOTTY):   # a pty has no modem lines
                        raise
            a = termios.tcgetattr(self.fd)
            a[0] = 0                                              # iflag: raw
            a[1] = 0                                              # oflag
            a[2] = (a[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS)) \
                | termios.CS8 | termios.CREAD | termios.CLOCAL
            a[3] = 0                                              # lflag: no echo, no canonical
            a[4] = a[5] = speed
            a[6][termios.VMIN], a[6][termios.VTIME] = 0, 0
            termios.tcsetattr(self.fd, termios.TCSANOW, a)
            termios.tcflush(self.fd, termios.TCIOFLUSH)
        except Exception:
            os.close(self.fd)
            raise
        self.device = device

    def read(self, n: int, timeout: float = 0.05) -> bytes:
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return b""
        try:
            return os.read(self.fd, n)
        except BlockingIOError:
            return b""

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            try:
                k = os.write(self.fd, view)
                view = view[k:]
            except BlockingIOError:
                select.select([], [self.fd], [], 0.05)

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


class Board:
    def __init__(self, port, on_imu: Callable | None = None, on_battery: Callable | None = None,
                 on_gamepad: Callable | None = None, on_button: Callable | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.port = port
        self.clock = clock
        self.cb = {"imu": on_imu, "battery": on_battery, "gamepad": on_gamepad, "button": on_button}
        self.decoder = P.Decoder()
        self.stats = Counter()
        self.last = {}                          # kind -> (time, value) of the newest frame of each kind
        self.port_error = ""
        self._wlock = threading.Lock()
        self._rlock = threading.Lock()          # one servo read on the bus at a time
        self._want = None                       # (sid, cmd) being waited for
        self._got = None
        self._event = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, name="rsp_hw_reader", daemon=True)
        self._thread.start()

    # ---- writing ----
    def send(self, data: bytes) -> bool:
        with self._wlock:
            try:
                self.port.write(data)
                self.stats["tx_frames"] += 1
                return True
            except OSError as e:
                self.port_error = f"write: {e}"
                self.stats["tx_errors"] += 1
                return False

    def move(self, duration_s: float, pulses: list[tuple[int, int]]) -> bool:
        return self.send(P.servo_move(duration_s, pulses)) if pulses else True

    def stop_servos(self, ids: list[int]) -> bool:
        return self.send(P.servo_stop(ids)) if ids else True

    def torque(self, sid: int, on: bool) -> bool:
        return self.send(P.servo_torque(sid, on))

    # ---- servo reads ----
    def read(self, sid: int, what: str, timeout: float = 0.03):
        """One value of one servo, or None (no answer within timeout, or the servo said it failed).
        Values with one field come back as a number, the limits as a tuple."""
        cmd = P.READ_BY_NAME[what]
        with self._rlock:
            self._got = None
            self._want = (int(sid), cmd)
            self._event.clear()
            t0 = self.clock()
            if not self.send(P.servo_read(sid, cmd)):
                self._want = None
                return None
            ok = self._event.wait(timeout)
            self._want = None
            rep = self._got
        if not ok or rep is None:
            self.stats["read_timeouts"] += 1
            return None
        self.stats["read_ok" if rep.ok else "read_failed"] += 1
        self.stats["read_time_us_sum"] += int((self.clock() - t0) * 1e6)
        if not rep.ok:
            return None
        return rep.value[0] if len(rep.value) == 1 else rep.value

    # ---- receiving ----
    def _reader(self):
        while not self._stop.is_set():
            try:
                data = self.port.read(512)
            except OSError as e:
                self.port_error = f"read: {e}"
                self.stats["rx_errors"] += 1
                time.sleep(0.2)
                continue
            except Exception as e:            # noqa: BLE001 - keep reading whatever happens
                self.port_error = f"read: {e!r}"
                self.stats["rx_errors"] += 1
                time.sleep(0.05)
                continue
            if not data:
                continue
            now = self.clock()
            self.stats["rx_bytes"] += len(data)
            for func, payload in self.decoder.feed(data):
                try:
                    self._dispatch(func, payload, now)
                except Exception as e:        # noqa: BLE001 - a callback error must not stop the reader
                    self.stats["dispatch_errors"] += 1
                    self.port_error = f"dispatch: {e!r}"

    def _dispatch(self, func: int, payload: bytes, now: float):
        if func == P.Func.BUS_SERVO:
            rep = P.parse_servo_reply(payload)
            if rep is None:
                self.stats["rx_bad_servo"] += 1
                return
            want = self._want
            if want is not None and (rep.sid, rep.cmd) == want:
                self._got = rep
                self._event.set()
            else:
                self.stats["rx_stale_replies"] += 1
            return
        kind, value = None, None
        if func == P.Func.IMU:
            kind, value = "imu", P.parse_imu(payload)
        elif func == P.Func.SYS:
            kind, value = "battery", P.parse_battery(payload)
        elif func == P.Func.GAMEPAD:
            kind, value = "gamepad", P.parse_gamepad(payload)
        elif func == P.Func.KEY and len(payload) >= 2:
            kind, value = "button", (payload[0], payload[1])
        if kind is None or value is None:
            self.stats["rx_other"] += 1
            return
        self.stats[f"rx_{kind}"] += 1
        self.last[kind] = (now, value)
        cb = self.cb.get(kind)
        if cb is not None:
            cb(now, value)

    def counters(self) -> dict:
        d = dict(self.stats)
        d.update(frames=self.decoder.frames, crc_errors=self.decoder.crc_errors, dropped_bytes=self.decoder.dropped)
        return d

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.port.close()
