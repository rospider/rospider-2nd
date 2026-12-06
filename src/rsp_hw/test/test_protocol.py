"""protocol.py against the bytes the vendor SDK puts on the wire (test/golden.json, recorded 12/05 from the
SDK in local/reference with a capturing port), and the decoder against broken input."""
import json
import random
import struct
from pathlib import Path

import pytest

from rsp_hw import protocol as P

GOLDEN = json.loads((Path(__file__).parent / "golden.json").read_text())
CASES = {c["name"]: c for c in GOLDEN["cases"]}


def test_crc_matches_vendor():
    assert [P.crc8(bytes([i])) for i in range(256)] == GOLDEN["crc_single"]
    assert P.crc8(b"123456789") == GOLDEN["crc_abc"] == 0xA1


@pytest.mark.parametrize("name,build", [
    ("set_position", lambda: P.servo_move(0.055, [(5, 500), (3, 0), (1, 1000), (24, 560)])),
    ("set_position_long", lambda: P.servo_move(1.5, [(i, 300 + i) for i in range(1, 19)])),
    ("stop", lambda: P.servo_stop([1, 2, 3])),
    # the vendor's enable_torque(7, True) sends 0x0B, which UNLOADS the servo (measured 2026-11-05)
    ("torque_on", lambda: P.servo_torque(7, False)),
    ("torque_off", lambda: P.servo_torque(7, True)),
    ("buzzer", lambda: P.buzzer(1900, 0.3, 0.01, 1)),
    ("led", lambda: P.led(0.1, 0.9, 1, 1)),
    ("read_position", lambda: P.servo_read(13, "position")),
    ("read_vin", lambda: P.servo_read(13, "voltage")),
    ("read_temp", lambda: P.servo_read(13, "temperature")),
    ("read_torque", lambda: P.servo_read(13, "torque")),
    ("read_id", lambda: P.servo_read(13, "id")),
    ("read_offset", lambda: P.servo_read(13, "offset")),
    ("read_angle_limit", lambda: P.servo_read(13, "position_limit")),
    ("read_vin_limit", lambda: P.servo_read(13, "voltage_limit")),
    ("read_temp_limit", lambda: P.servo_read(13, "temperature_limit")),
])
def test_bytes_equal_vendor(name, build):
    assert [build().hex()] == CASES[name]["bytes"]


def test_move_clamps():
    f = P.servo_move(0.001, [(1, -50), (2, 1500)])
    func, payload = P.Decoder().feed(f)[0]
    kind, ms, pairs = P.parse_host_servo(payload)
    assert (kind, ms, pairs) == ("move", 20, [(1, 0), (2, 1000)])
    with pytest.raises(ValueError):
        P.servo_move(0.05, [(300, 500)])


def test_torque_bytes():
    assert P.servo_torque(7, False)[4] == 0x0B and P.servo_torque(7, True)[4] == 0x0C


def test_no_config_writes():
    """writing ids, offsets and limits into a servo is not offered (protocol.py docstring)"""
    for name in ("servo_set_id", "servo_set_offset", "servo_save_offset", "servo_set_limit", "servo_set_angle_limit"):
        assert not hasattr(P, name)
    with pytest.raises(ValueError):
        P.servo_read(1, 0x10)                      # 0x10 = write id on the vendor protocol


def test_decoder_chunks_garbage_and_crc():
    frames = [P.imu_frame((0.0, 0.0, 1.0), (1.0, 2.0, 3.0)), P.battery_frame(11800),
              P.reply(5, 0x05, (432,)), P.gamepad_frame(0x4000, 9, 10, -20, 0, 127)]
    bad = bytearray(P.battery_frame(10000))
    bad[-1] ^= 0xFF
    stream = b"\x00\xaa\x13" + frames[0] + bytes(bad) + b"\xaa" + frames[1] + frames[2] + b"\xaa\x55\x30" + frames[3]
    rng = random.Random(1)
    for _ in range(20):
        d = P.Decoder()
        out, i = [], 0
        while i < len(stream):
            k = rng.randint(1, 7)
            out += d.feed(stream[i:i + k])
            i += k
        assert [f for f, _ in out] == [P.Func.IMU, P.Func.SYS, P.Func.BUS_SERVO, P.Func.GAMEPAD]
        assert d.crc_errors == 1


def test_parsers():
    (acc, gyro) = P.parse_imu(P.Decoder().feed(P.imu_frame((0.0, 0.5, 1.0), (90.0, 0.0, -180.0)))[0][1])
    assert acc == pytest.approx((0.0, 0.5 * 9.80665, 9.80665))
    assert gyro == pytest.approx((1.5707963, 0.0, -3.1415927), rel=1e-6)
    assert P.parse_battery(P.Decoder().feed(P.battery_frame(11234))[0][1]) == 11234
    r = P.parse_servo_reply(P.Decoder().feed(P.reply(9, 0x32, (20, 980)))[0][1])
    assert (r.sid, r.name, r.ok, r.value) == (9, "position_limit", True, (20, 980))
    r = P.parse_servo_reply(P.Decoder().feed(P.reply(9, 0x05, None))[0][1])
    assert (r.ok, r.value) == (False, ())
    axes, buttons = P.parse_gamepad(struct.pack("<HB4b", 0x4000 | 0x0002 | 0x0004, 13, 127, -128, 0, 64))
    assert axes[:4] == pytest.approx([-1.0, -1.0, 0.0, 64 / 127])
    assert axes[4:] == [1.0, 0.0, -1.0, 0.0]
    assert buttons[6] == 1 and buttons[10] == 1 and sum(buttons) == 2
