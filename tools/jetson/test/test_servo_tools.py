"""servo_step_test.py와 bus_rate_test.py를 가짜 보드로 돌려 본다. 실물 없이 PC에서 실행한다.

    python3 -m pytest -q tools/jetson/test     (pytest가 없으면: python3 tools/jetson/test/test_servo_tools.py)

가짜 보드는 지연 30 ms, 최고 속도 1300펄스/s, 불감대 2펄스인 서보를 흉내 낸다.
"""
import importlib.util
import io
import json
import os
import queue
import struct
import sys
import time
import types
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
LATENCY_S, SPEED_TICKS_S, DEADBAND = 0.030, 1300.0, 2
SENT = []


class FakeServo:
    def __init__(self, position):
        self.start, self.target, self.t0, self.duration = float(position), float(position), 0.0, 0.0

    def position(self, now):
        t = now - self.t0 - LATENCY_S
        if t <= 0:
            return self.start
        speed = SPEED_TICKS_S
        if self.duration > 0:
            speed = min(speed, abs(self.target - self.start) / self.duration)
        step = min(abs(self.target - self.start), speed * t)
        return self.start + step * (1 if self.target >= self.start else -1)

    def command(self, target, duration, now):
        current = self.position(now)
        if abs(target - current) < DEADBAND:
            return
        self.start, self.target, self.t0, self.duration = current, float(target), now, duration


class FakeBoard:
    dead = ()

    def __init__(self, device=None):
        self.bus_servo_queue = queue.Queue()
        self.servos = {i: FakeServo(300 + 20 * i) for i in range(1, 25)}

    def enable_reception(self):
        pass

    def get_battery(self):
        return 11400

    def buf_write(self, function, data):
        data = bytes(data)
        SENT.append(data)
        now = time.monotonic()
        if data[0] == 0x05 and data[1] not in self.dead:
            time.sleep(0.0012)
            self.bus_servo_queue.put(struct.pack(
                '<BBbh', data[1], 0x05, 0, int(round(self.servos[data[1]].position(now)))))
        elif data[0] in (0x09, 0x0D) and data[1] not in self.dead:
            self.bus_servo_queue.put(struct.pack('<BBbB', data[1], data[0], 0, 40 if data[0] == 0x09 else 1))
        elif data[0] == 0x01:
            duration = struct.unpack('<H', data[1:3])[0] / 1000.0
            for k in range(data[3]):
                servo_id, target = struct.unpack('<BH', data[4 + 3 * k:7 + 3 * k])
                self.servos[servo_id].command(target, duration, now)

    def bus_servo_set_position(self, duration, positions):
        duration = int(duration * 1000)
        data = [0x01, duration & 0xFF, 0xFF & (duration >> 8), len(positions)]
        for i in positions:
            data.extend(struct.pack('<BH', i[0], i[1]))
        self.buf_write('BUS', data)

    def bus_servo_stop(self, servo_id):
        self.buf_write('BUS', [0x03, len(servo_id)] + list(servo_id))


def load(name, argv):
    """도구를 모듈로 읽고, 보드와 종료 처리를 가짜로 바꾼다."""
    sys.modules['ros_robot_controller_sdk'] = types.SimpleNamespace(
        Board=FakeBoard, PacketFunction=types.SimpleNamespace(PACKET_FUNC_BUS_SERVO='BUS'))
    sys.argv = [name] + [str(a) for a in argv]
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, '..', name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DEVICE = '/dev/null'
    module.subprocess = types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(stdout=''))

    def fake_exit(code):
        raise SystemExit(code)
    module.os = types.SimpleNamespace(path=os.path, _exit=fake_exit)
    return module


def run(name, *argv):
    SENT.clear()
    module = load(name, argv)
    out = io.StringIO()
    code = 0
    with redirect_stdout(out):
        try:
            module.main()
        except SystemExit as exc:
            code = exc.code
    rows = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith('{')]
    return code, rows, list(SENT)


def moves(sent):
    return [d for d in sent if d[0] == 0x01]


def test_check_sends_no_motion():
    code, rows, sent = run('servo_step_test', 'check', 4)
    assert code == 0 and rows[0]['start']['position'] == 380
    assert not moves(sent) and all(d[1] == 4 for d in sent)


def test_step_measures_latency_and_speed():
    code, rows, sent = run('servo_step_test', 'step', 4, 100, 0, 1)
    assert code == 0
    go = next(r for r in rows if r.get('name') == 'go1')
    assert 25 <= go['latency_ms'] <= 45, go['latency_ms']
    assert 1100 <= go['max_speed_ticks_s'] <= 1500, go['max_speed_ticks_s']
    assert 1150 <= go['speed_10_90_ticks_s'] <= 1450, go['speed_10_90_ticks_s']
    assert abs(go['final_error_ticks']) <= 1
    back = next(r for r in rows if r.get('name') == 'back1')
    assert abs(back['final_ticks'] - 380) <= 1
    assert all(d[4] == 4 and d[3] == 1 for d in moves(sent))
    assert rows[-1]['end']['position'] == 380


def test_step_with_duration_follows_ramp():
    code, rows, _ = run('servo_step_test', 'step', 4, 40, 400, 1)
    go = next(r for r in rows if r.get('name') == 'go1')
    assert code == 0 and 90 <= go['speed_10_90_ticks_s'] <= 110, go['speed_10_90_ticks_s']


def test_step_refuses_out_of_range():
    # 펄스 초과, 이동시간 초과, 반복 초과, 팔 서보, 목표가 120~880 밖(ID 1은 320에서 시작, ID 24는 다리 아님)
    for argv in (('step', 4, 121, 0), ('step', 4, 40, 2001), ('step', 4, 40, 0, 6), ('step', 19, 61, 0),
                 ('step', 0, 40, 0), ('deadband', 25), ('step', 24, 60, 0)):  # 가짜 ID 24는 780에서 시작해 +60이 그리퍼 범위(400~780) 밖
        code, _, sent = run('servo_step_test', *argv)
        assert code not in (0, None) and not moves(sent), argv


def test_step_refuses_target_outside_safe_range():
    module = load('servo_step_test', ['check', 4])
    original = FakeBoard.__init__

    def near_limit(self, device=None):
        original(self, device)
        self.servos[4] = FakeServo(850)
    FakeBoard.__init__ = near_limit
    try:
        code, _, sent = run('servo_step_test', 'step', 4, 40, 0)
    finally:
        FakeBoard.__init__ = original
    assert code not in (0, None) and not moves(sent)


def test_arm_step_allowed_within_small_range():
    code, rows, sent = run('servo_step_test', 'step', 20, -40, 0, 1)  # 가짜 ID 20은 700에서 시작
    assert code == 0 and all(d[4] == 20 for d in moves(sent))
    assert abs(next(r for r in rows if r.get('name') == 'go1')['final_ticks'] - 660) <= 1


def test_guard_blocks_other_servo_and_far_target():
    module = load('servo_step_test', ['check', 4])
    servo = module.Servo(sys.modules['ros_robot_controller_sdk'], 4, allow_motion=True)
    servo.limit_to(380)
    servo.move(400, 100)
    for bad in (lambda: servo.board.bus_servo_set_position(0.1, [[5, 400]]),
                lambda: servo.board.bus_servo_set_position(0.1, [[4, 501]]),
                lambda: servo.board.bus_servo_set_position(0.1, [[4, 400], [5, 400]]),
                lambda: servo.board.buf_write('BUS', [0x0B, 4]),
                lambda: servo.board.buf_write('OTHER', [0x05, 4])):
        try:
            bad()
        except RuntimeError:
            continue
        raise AssertionError('차단되지 않음')
    readonly = module.Servo(sys.modules['ros_robot_controller_sdk'], 4, allow_motion=False)
    try:
        readonly.move(381, 100)
    except RuntimeError:
        return
    raise AssertionError('check 단계에서 위치 명령이 나감')


def test_deadband_finds_two_ticks():
    code, rows, _ = run('servo_step_test', 'deadband', 4)
    assert code == 0
    moved = {r['name']: abs(r['moved_ticks']) for r in rows if r.get('name', '').startswith('deadband+')}
    assert moved['deadband+1'] < 0.5 and moved['deadband+2'] >= 1.5, moved


def test_dead_servo_stops_before_motion():
    FakeBoard.dead = (4,)
    try:
        code, _, sent = run('servo_step_test', 'step', 4, 40, 0)
    finally:
        FakeBoard.dead = ()
    assert code not in (0, None) and not moves(sent)


def test_bus_read_only_sends_reads():
    FakeBoard.dead = (1,)
    try:
        code, rows, sent = run('bus_rate_test', 'read', 20)
    finally:
        FakeBoard.dead = ()
    assert code == 0 and rows[0]['missing'] == [1] and len(rows[0]['ids']) == 17
    assert all(d[0] == 0x05 for d in sent)
    assert rows[1]['cycle']['rate_hz'] > 5 and rows[1]['read_failures'] == 0


def test_bus_readwrite_holds_start_positions():
    code, rows, sent = run('bus_rate_test', 'readwrite', 10, 55)
    assert code == 0 and rows[1]['worst_drift_ticks'] == 0
    writes = moves(sent)
    assert len(writes) == 10 and all(d[3] == 18 for d in writes)
    module = load('bus_rate_test', ['read'])
    bus = module.Bus(sys.modules['ros_robot_controller_sdk'], allow_write=True)
    bus.hold = {4: 380}
    try:
        bus.board.bus_servo_set_position(0.055, [[4, 381]])
    except RuntimeError:
        return
    raise AssertionError('시작 위치와 다른 목표가 나감')


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print('FAIL', name, repr(exc))
    sys.exit(1 if failed else 0)
