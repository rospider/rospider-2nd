"""board.py over a real pseudo terminal against the stand-in board (fake_board.py)."""
import time
from pathlib import Path

import pytest

from rsp_hw.board import Board, SerialPort
from rsp_hw.fake_board import FakeBoard
from rsp_hw.servo_table import ServoTable

CFG = Path(__file__).resolve().parents[2] / "rsp_description" / "config"


@pytest.fixture
def rig():
    fb = FakeBoard(missing=[7], reply_ms=2.0, imu_hz=200.0, start_pulses={5: 420}).start()
    got = {"imu": [], "battery": []}
    b = Board(SerialPort(fb.slave_path), on_imu=lambda t, v: got["imu"].append(v),
              on_battery=lambda t, v: got["battery"].append(v))
    yield fb, b, got
    b.close()
    fb.stop()


def test_reads_and_missing_servo_does_not_hang(rig):
    fb, b, _ = rig
    assert b.read(5, "position") == 420
    assert b.read(5, "temperature") == fb.temps[5]
    assert b.read(5, "position_limit") == (0, 1000)
    t0 = time.monotonic()
    assert b.read(7, "position", timeout=0.03) is None            # never answers
    assert time.monotonic() - t0 < 0.1
    assert b.read(5, "position") == 420                            # and the next read still works
    assert b.counters()["read_timeouts"] == 1


def test_move_reaches_target(rig):
    fb, b, _ = rig
    assert b.move(0.1, [(5, 600), (3, 300)])
    time.sleep(0.4)
    assert b.read(5, "position") == 600
    assert b.read(3, "position") == 300
    moves = [e for e in fb.log if e[1] == "move"]
    assert moves[-1][2:] == (100, [(5, 600), (3, 300)])


def test_imu_and_battery_frames(rig):
    _, b, got = rig
    time.sleep(1.2)
    assert len(got["imu"]) > 100
    acc, gyro = got["imu"][-1]
    assert acc[2] == pytest.approx(9.81, abs=0.2)
    assert got["battery"] and got["battery"][-1] == 11800
    assert b.counters()["crc_errors"] == 0


def test_many_reads_while_streaming(rig):
    """reads interleaved with 200 Hz IMU frames: every answer matched to its own question"""
    _, b, _ = rig
    for k in range(100):
        sid = [1, 2, 3, 5, 6][k % 5]
        v = b.read(sid, "position")
        assert v == (420 if sid == 5 else 500)
    assert b.counters().get("rx_stale_replies", 0) == 0


def test_servo_table():
    t = ServoTable.load([str(CFG / "servos.yaml"), str(CFG / "servos_arm.yaml")], ["r_joint:24"])
    assert t.ids() == list(range(1, 25))
    assert t.name(5) == "coxa_LF_joint" and t.name(19) == "joint1" and t.name(24) == "r_joint"
    for sid in t.ids():
        assert t.rad_to_pulse(sid, t.pulse_to_rad(sid, 377)) == pytest.approx(377)
    assert t.clamp(22, 10) == 80 and t.clamp(22, 999) == 980      # the arm servo's stored limits
    with pytest.raises(ValueError):
        ServoTable.load([str(CFG / "servos.yaml")], ["x:5"])     # id used twice
