#!/usr/bin/env python3
"""다리 서보 18개를 읽고 쓰는 한 바퀴에 걸리는 시간을 잰다. 젯슨에서 실행한다.

정책 주기(18 Hz)의 근거를 실물에서 확인하는 도구다.

단계:
    read [바퀴 수]              18개 위치를 차례로 읽기만 한다. **서보는 움직이지 않는다.**
    readwrite [바퀴 수] [ms]    한 바퀴마다 18개를 읽고, 시작 때 읽은 위치를 한 패킷으로 다시 보낸다.
                               **위치 명령을 보내므로 승인이 필요하다.** 목표가 지금 위치와 같아 움직임은
                               몇 펄스 안이어야 한다. ms는 명령의 이동시간(기본 55).

쓰기만 할 때의 한계는 이 도구로 잴 수 없다. 쓰기 호출은 보드에 넘기면 바로 돌아오고, 보드가 버스로
내보내는 데 걸린 시간은 젯슨에서 보이지 않기 때문이다. readwrite에서는 뒤따르는 읽기가 그 시간을 포함한다.

안전 장치: 나가는 패킷은 다리 서보의 위치 읽기와 위치 명령으로 제한한다. 위치 명령의 목표는 시작 때
읽은 값과 같아야 한다. 어느 서보든 시작 위치에서 15펄스 넘게 벗어나면 정지하고 끝낸다.
드라이버(ros_robot_controller)가 포트를 쓰고 있으면 시작하지 않는다. 응답 없는 서보는 빼고 잰다.

PC의 프로젝트 폴더에서 실행:
    ssh ubuntu@192.168.55.1 'timeout 60 python3 - read 200' < tools/jetson/bus_rate_test.py
"""
import json
import os
import queue
import statistics
import struct
import subprocess
import sys
import time

SDK_DIR = os.path.expanduser(
    '~/ros2_ws/src/driver/ros_robot_controller/ros_robot_controller')
DEVICE = '/dev/rrc'
LEG_IDS = list(range(1, 19))
MAX_CYCLES = 1000
MAX_DRIFT_TICKS = 15
READ_TIMEOUT_S = 0.05
MIN_DURATION_MS, MAX_DURATION_MS = 20, 1000

READ_POSITION = 0x05
SET_POSITION = 0x01
STOP = 0x03
UNPACK = '<BBbh'


def summarise(values_ms):
    """시간 목록[ms]의 통계. 보드 없이 시험할 수 있다."""
    values = sorted(values_ms)
    if not values:
        return {}
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    mean = statistics.mean(values)
    return {'mean_ms': round(mean, 3), 'p50_ms': round(pick(0.5), 3), 'p99_ms': round(pick(0.99), 3),
            'max_ms': round(values[-1], 3), 'rate_hz': round(1000.0 / mean, 2)}


class Bus:
    def __init__(self, sdk, allow_write):
        self.board = sdk.Board(device=DEVICE)
        self.function = sdk.PacketFunction.PACKET_FUNC_BUS_SERVO
        self.allow_write = allow_write
        self.hold = {}
        self.original_write = self.board.buf_write
        self.board.buf_write = self.guarded_write
        self.board.enable_reception()
        time.sleep(0.2)

    def guarded_write(self, packet_function, data):
        data = bytes(data)
        if packet_function != self.function or not self.is_allowed(data):
            raise RuntimeError(f'차단: {packet_function} {data.hex()}')
        self.original_write(packet_function, data)

    def is_allowed(self, data):
        if data[0] == READ_POSITION:
            return len(data) == 2 and data[1] in LEG_IDS
        if data[0] == STOP:
            return set(data[2:]) <= set(LEG_IDS)
        if data[0] == SET_POSITION and self.allow_write and self.hold:
            if len(data) != 4 + 3 * data[3]:
                return False
            for k in range(data[3]):
                servo_id, target = struct.unpack('<BH', data[4 + 3 * k:7 + 3 * k])
                if self.hold.get(servo_id) != target:
                    return False
            return True
        return False

    def read(self, servo_id):
        queue_ = self.board.bus_servo_queue
        while not queue_.empty():
            queue_.get_nowait()
        self.board.buf_write(self.function, [READ_POSITION, servo_id])
        try:
            reply = struct.unpack(UNPACK, queue_.get(timeout=READ_TIMEOUT_S))
        except (queue.Empty, struct.error):
            return None
        if reply[0] != servo_id or reply[2] != 0:
            return None
        return reply[3]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode not in ('read', 'readwrite'):
        sys.exit(__doc__)
    cycles = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    duration_ms = int(sys.argv[3]) if len(sys.argv) > 3 else 55
    if not 1 <= cycles <= MAX_CYCLES:
        sys.exit(f'중단: 바퀴 수는 1~{MAX_CYCLES}')
    if not MIN_DURATION_MS <= duration_ms <= MAX_DURATION_MS:
        sys.exit(f'중단: 이동시간은 {MIN_DURATION_MS}~{MAX_DURATION_MS} ms')
    if not os.path.exists(DEVICE):
        sys.exit(f'중단: {DEVICE} 없음')
    running = subprocess.run(
        ['pgrep', '-f', 'lib/ros_robot_controller/ros_robot_controller'],
        capture_output=True, text=True, check=False)
    if running.stdout.strip():
        sys.exit('중단: ros_robot_controller가 실행 중')
    sys.path.insert(0, SDK_DIR)
    import ros_robot_controller_sdk as sdk

    bus = Bus(sdk, allow_write=mode != 'read')
    first = {i: bus.read(i) for i in LEG_IDS}
    missing = [i for i, v in first.items() if v is None]
    ids = [i for i in LEG_IDS if i not in missing]
    if not ids:
        sys.exit('중단: 응답하는 다리 서보 없음')
    bus.hold = {i: first[i] for i in ids}
    targets = [[i, first[i]] for i in ids]
    print(json.dumps({'mode': mode, 'cycles': cycles, 'ids': ids, 'missing': missing,
                      'start': first}), flush=True)

    cycle_ms, read_ms, write_ms = [], [], []
    failures, worst_drift = 0, 0
    try:
        for _ in range(cycles):
            t0 = time.monotonic()
            for servo_id in ids:
                a = time.monotonic()
                position = bus.read(servo_id)
                read_ms.append((time.monotonic() - a) * 1e3)
                if position is None:
                    failures += 1
                    continue
                drift = abs(position - first[servo_id])
                worst_drift = max(worst_drift, drift)
                if drift > MAX_DRIFT_TICKS:
                    raise RuntimeError(f'ID {servo_id}가 시작 위치에서 {drift}펄스 벗어남')
            if mode != 'read':
                a = time.monotonic()
                bus.board.bus_servo_set_position(duration_ms / 1000.0, targets)
                write_ms.append((time.monotonic() - a) * 1e3)
            cycle_ms.append((time.monotonic() - t0) * 1e3)
    except (RuntimeError, KeyboardInterrupt, BrokenPipeError) as exc:
        bus.board.bus_servo_stop(ids)
        sys.stderr.write(f'정지: {exc!r}\n')
        os._exit(1)

    last = {i: bus.read(i) for i in ids}
    print(json.dumps({'cycle': summarise(cycle_ms), 'one_read': summarise(read_ms),
                      'one_write_call': summarise(write_ms), 'read_failures': failures,
                      'worst_drift_ticks': worst_drift, 'end': last}), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
