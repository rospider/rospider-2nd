"""The serial protocol between the Jetson and the ROSpider controller board (STM32), without ROS.

Written for rsp_hw from the protocol's observable behaviour (the bytes the vendor SDK puts on the wire,
recorded as golden vectors in test/golden.json); no vendor code is copied (final-plan.md 4.2: the
vendor SDK carries no licence).

Frame (both directions):  0xAA 0x55  function  length  payload[length]  crc8(function, length, payload)
crc8 is CRC-8/MAXIM (Dallas 1-Wire: reflected polynomial 0x8C, initial 0; check value of "123456789" = 0xA1).

Bus-servo payloads (function 5), host -> board:
  0x01 duration_ms(u16) count (id u8, pulse u16) * count   move servos to pulses over duration
  0x03 count id * count                                    stop servos where they are
  0x0B id / 0x0C id                                        torque OFF (unload) / torque on
      (measured on the robot 2026-11-05, JETSON_SETUP.md: 0x0B unloads although the vendor SDK calls it
      enable_torque(id, 1); 0x0C did not unload. That 0x0C loads again is the servo protocol, not measured.)
  <read command> id                                        read one value (READS below)
board -> host reply to a read:  id  command  status(i8, 0 = ok)  value
Other functions the board sends on its own: 0 system (0x04 + battery u16 mV), 6 key (id, event),
7 IMU (6 x f32: acceleration in g, rate in deg/s), 8 gamepad (buttons u16, hat u8, lx ly rx ry i8).

Deliberately NOT here: writing a servo id, offset, angle / voltage / temperature limits, saving the
offset. Those change what is stored inside a servo and are done with the vendor tools, by hand.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

HEADER = b"\xaa\x55"
MAX_PAYLOAD = 255
PULSE_MIN, PULSE_MAX = 0, 1000
DURATION_MIN_MS, DURATION_MAX_MS = 20, 30000      # the vendor's servo manager clamps to 0.02..30 s
GRAVITY = 9.80665


class Func(IntEnum):
    SYS = 0
    LED = 1
    BUZZER = 2
    MOTOR = 3
    PWM_SERVO = 4
    BUS_SERVO = 5
    KEY = 6
    IMU = 7
    GAMEPAD = 8
    SBUS = 9
    OLED = 10


FUNC_LIMIT = 11                      # first function number the board never uses: resynchronise

SERVO_MOVE, SERVO_STOP = 0x01, 0x03
TORQUE_OFF, TORQUE_ON = 0x0B, 0x0C       # 0x0B UNLOADS (see the docstring)
SYS_BATTERY = 0x04

# read command -> (name, struct format of the value after id, command, status)
READS = {
    0x05: ("position", "<h"),
    0x07: ("voltage", "<H"),          # mV
    0x09: ("temperature", "<B"),      # deg C
    0x0D: ("torque", "<b"),
    0x12: ("id", "<B"),
    0x22: ("offset", "<b"),
    0x32: ("position_limit", "<HH"),
    0x36: ("voltage_limit", "<HH"),
    0x3A: ("temperature_limit", "<B"),
}
READ_BY_NAME = {name: cmd for cmd, (name, _) in READS.items()}


def _crc_table() -> list[int]:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8C if c & 1 else c >> 1
        table.append(c)
    return table


_CRC = _crc_table()


def crc8(data: bytes) -> int:
    c = 0
    for b in data:
        c = _CRC[c ^ b]
    return c


def frame(func: int, payload: bytes) -> bytes:
    payload = bytes(payload)
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload of {len(payload)} bytes, at most {MAX_PAYLOAD}")
    body = bytes([int(func), len(payload)]) + payload
    return HEADER + body + bytes([crc8(body)])


# ---- host -> board -------------------------------------------------------------------------------

def _check_id(sid: int) -> int:
    sid = int(sid)
    if not 0 <= sid <= 254:
        raise ValueError(f"servo id {sid}")
    return sid


def servo_move(duration_s: float, pulses: list[tuple[int, int]]) -> bytes:
    """Move servos to pulses over duration_s. Pulses are clamped to 0..1000, the duration to 0.02..30 s."""
    ms = int(duration_s * 1000)
    ms = min(max(ms, DURATION_MIN_MS), DURATION_MAX_MS)
    out = bytearray([SERVO_MOVE]) + struct.pack("<HB", ms, len(pulses))
    for sid, p in pulses:
        out += struct.pack("<BH", _check_id(sid), int(min(max(round(p), PULSE_MIN), PULSE_MAX)))
    return frame(Func.BUS_SERVO, bytes(out))


def servo_stop(ids: list[int]) -> bytes:
    return frame(Func.BUS_SERVO, bytes([SERVO_STOP, len(ids)] + [_check_id(i) for i in ids]))


def servo_torque(sid: int, on: bool) -> bytes:
    return frame(Func.BUS_SERVO, bytes([TORQUE_ON if on else TORQUE_OFF, _check_id(sid)]))


def servo_read(sid: int, what: str | int) -> bytes:
    cmd = READ_BY_NAME[what] if isinstance(what, str) else int(what)
    if cmd not in READS:
        raise ValueError(f"not a read command: {what}")
    return frame(Func.BUS_SERVO, bytes([cmd, _check_id(sid)]))


def buzzer(freq_hz: int, on_s: float, off_s: float, repeat: int = 1) -> bytes:
    return frame(Func.BUZZER, struct.pack("<HHHH", int(freq_hz), int(on_s * 1000), int(off_s * 1000), int(repeat)))


def led(on_s: float, off_s: float, repeat: int = 1, led_id: int = 1) -> bytes:
    return frame(Func.LED, struct.pack("<BHHH", int(led_id), int(on_s * 1000), int(off_s * 1000), int(repeat)))


# ---- board -> host -------------------------------------------------------------------------------

class Decoder:
    """Byte stream -> (function, payload) frames. Survives garbage, cut frames and bad checksums
    (counted in `crc_errors`, `dropped`)."""

    def __init__(self):
        self.buf = bytearray()
        self.frames = 0
        self.crc_errors = 0
        self.dropped = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buf += data
        out = []
        b = self.buf
        while True:
            i = b.find(HEADER)
            if i < 0:
                keep = 1 if b[-1:] == HEADER[:1] else 0
                self.dropped += len(b) - keep
                del b[:len(b) - keep]
                return out
            if i:
                self.dropped += i
                del b[:i]
            if len(b) < 4:
                return out
            func, n = b[2], b[3]
            if func >= FUNC_LIMIT:
                self.dropped += 2
                del b[:2]
                continue
            if len(b) < 5 + n:
                return out
            body = bytes(b[2:4 + n])
            if crc8(body) != b[4 + n]:
                self.crc_errors += 1
                del b[:2]                     # look for the next header inside this one
                continue
            self.frames += 1
            out.append((func, bytes(body[2:])))
            del b[:5 + n]


@dataclass
class ServoReply:
    sid: int
    cmd: int
    ok: bool
    value: tuple

    @property
    def name(self) -> str:
        return READS.get(self.cmd, ("?", ""))[0]


def parse_servo_reply(payload: bytes) -> ServoReply | None:
    if len(payload) < 3 or payload[1] not in READS:
        return None
    sid, cmd, status = struct.unpack_from("<BBb", payload)
    fmt = READS[cmd][1]
    if status != 0 or len(payload) < 3 + struct.calcsize(fmt):
        return ServoReply(sid, cmd, False, ())
    return ServoReply(sid, cmd, True, struct.unpack_from(fmt, payload, 3))


def parse_imu(payload: bytes):
    """-> (ax, ay, az) [m/s^2], (gx, gy, gz) [rad/s] in the board's frame."""
    if len(payload) != 24:
        return None
    ax, ay, az, gx, gy, gz = struct.unpack("<6f", payload)
    d = 3.141592653589793 / 180.0
    return (ax * GRAVITY, ay * GRAVITY, az * GRAVITY), (gx * d, gy * d, gz * d)


def parse_battery(payload: bytes) -> int | None:
    """-> millivolts, from a system frame with sub-command 0x04."""
    if len(payload) == 3 and payload[0] == SYS_BATTERY:
        return struct.unpack_from("<H", payload, 1)[0]
    return None


# gamepad button bit -> sensor_msgs/Joy index, as the vendor driver publishes /ros_robot_controller/joy
# (rsp_teleop reads that layout): buttons cross 0, circle 1, square 3, triangle 4, l1 6, r1 7,
# select 10, start 11; R2 and L2 are axes 4 and 5 (1.0 when pressed).
_BUTTONS = {0x0100: 0, 0x0200: 1, 0x0800: 3, 0x1000: 4, 0x4000: 6, 0x8000: 7, 0x0004: 10, 0x0008: 11}
_AXIS_BUTTONS = {0x0002: 4, 0x0001: 5}


def _stick(v: int, flip: bool) -> float:
    a = v / 127.0 if v > 0 else v / 128.0 if v < 0 else 0.0
    return -a if flip else a


def parse_gamepad(payload: bytes):
    """-> (axes[8], buttons[16]) in the vendor driver's Joy layout:
    axes lx, ly, rx, ry, r2, l2, hat_x, hat_y (lx and rx sign-flipped as the vendor does)."""
    if len(payload) != 7:
        return None
    buttons_bits, hat, lx, ly, rx, ry = struct.unpack("<HB4b", payload)
    axes = [_stick(lx, True), _stick(ly, False), _stick(rx, True), _stick(ry, False), 0.0, 0.0, 0.0, 0.0]
    buttons = [0] * 16
    for bit, i in _BUTTONS.items():
        if buttons_bits & bit:
            buttons[i] = 1
    for bit, i in _AXIS_BUTTONS.items():
        if buttons_bits & bit:
            axes[i] = 1.0
    axes[6] = {9: 1.0, 13: -1.0}.get(hat, 0.0)
    axes[7] = {11: -1.0, 15: 1.0}.get(hat, 0.0)
    return axes, buttons


# ---- board side (used by the stand-in board in fake_board.py and by tests) ------------------------

def reply(sid: int, cmd: int, value: tuple | None) -> bytes:
    """The board's answer to a read; value None = the servo did not answer correctly (status -1)."""
    if value is None:
        return frame(Func.BUS_SERVO, struct.pack("<BBb", sid, cmd, -1))
    return frame(Func.BUS_SERVO, struct.pack("<BBb", sid, cmd, 0) + struct.pack(READS[cmd][1], *value))


def imu_frame(acc_g, gyro_dps) -> bytes:
    return frame(Func.IMU, struct.pack("<6f", *acc_g, *gyro_dps))


def battery_frame(mv: int) -> bytes:
    return frame(Func.SYS, struct.pack("<BH", SYS_BATTERY, int(mv)))


def gamepad_frame(buttons: int, hat: int, lx: int, ly: int, rx: int, ry: int) -> bytes:
    return frame(Func.GAMEPAD, struct.pack("<HB4b", buttons, hat, lx, ly, rx, ry))


def parse_host_servo(payload: bytes):
    """Board side: a bus-servo payload from the host -> ("move", ms, [(id, pulse)]) / ("stop", ids) /
    ("torque", id, on) / ("read", cmd, id) / None."""
    if not payload:
        return None
    c = payload[0]
    if c == SERVO_MOVE and len(payload) >= 4:
        ms, n = struct.unpack_from("<HB", payload, 1)
        if len(payload) != 4 + 3 * n:
            return None
        return "move", ms, [struct.unpack_from("<BH", payload, 4 + 3 * k) for k in range(n)]
    if c == SERVO_STOP and len(payload) >= 2 and len(payload) == 2 + payload[1]:
        return "stop", list(payload[2:])
    if c in (TORQUE_ON, TORQUE_OFF) and len(payload) == 2:
        return "torque", payload[1], c == TORQUE_ON
    if c in READS and len(payload) == 2:
        return "read", c, payload[1]
    return None
