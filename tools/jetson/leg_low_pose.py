#!/usr/bin/env python3
"""다리 서보(ID 1~18)만 아주 천천히 움직여 낮은 자세로 보낸다. 젯슨에서 실행한다.

ROS 노드를 띄우지 않으므로 대기 중인 init_pose를 풀지 않는다. 팔과 그리퍼로는 명령을 보내지 않는다.

단계:
    check    값을 읽고 계획만 출력한다. 아무것도 움직이지 않는다.
    prep     발이 공중에 있는 상태로 다리를 정렬한다. 몸은 바닥에 그대로 있다. 약 30초.
    low      발을 내려 몸을 약 30 mm 든다 (동작 그룹 stand_low와 같은 값). 약 15초.
    rest     low에서 prep으로 되돌려 몸을 바닥에 내린다. 약 25초.
    down     부팅 후 서 있는 자세에서 prep으로 몸을 바닥에 내린다. 약 25초.
    release  몸이 바닥에 있는 자세(측정 자세 ~ prep 경로)에서만 다리 토크를 끈다.

PC의 프로젝트 폴더에서 실행:
    ssh ubuntu@192.168.55.1 'timeout 300 python3 - check' < tools/jetson/leg_low_pose.py

멈출 때: PC에서 Ctrl+C를 누르면 다음 출력 때(최대 약 5초) 서보를 멈추고 자세를 유지한다.
"""
import math
import os
import queue
import struct
import subprocess
import sys
import time

SDK_DIR = os.path.expanduser(
    '~/ros2_ws/src/driver/ros_robot_controller/ros_robot_controller')
DEVICE = '/dev/rrc'
LEG_IDS = list(range(1, 19))

# 2026-11-05 측정값. 다리가 달라졌으면 계산한 경로가 맞지 않으므로 시작하지 않는다.
MEASURED = {
    1: 250, 2: 678, 3: 394, 4: 637, 5: 318, 6: 539, 7: 195, 8: 603, 9: 430,
    10: 689, 11: 455, 12: 715, 13: 732, 14: 414, 15: 6, 16: 918, 17: 602, 18: 398,
}
# 계산으로 정한 값: 발 높이 약 +12 mm (공중), 수평 거리는 stand_low와 같음
PREP = {
    1: 728, 2: 272, 3: 100, 4: 900, 5: 500, 6: 500, 7: 728, 8: 272, 9: 100,
    10: 900, 11: 500, 12: 500, 13: 728, 14: 272, 15: 100, 16: 900, 17: 500, 18: 500,
}
# 공식 동작 그룹 stand_low의 다리 값: 발 높이 약 -34 mm
LOW = {
    1: 700, 2: 300, 3: 222, 4: 778, 5: 500, 6: 500, 7: 700, 8: 300, 9: 222,
    10: 778, 11: 500, 12: 500, 13: 700, 14: 300, 15: 222, 16: 778, 17: 500, 18: 500,
}
# 2026-11-05 부팅 후 서 있을 때 측정한 다리 값
STAND = {
    1: 701, 2: 302, 3: 289, 4: 710, 5: 495, 6: 501, 7: 700, 8: 300, 9: 294,
    10: 706, 11: 501, 12: 506, 13: 701, 14: 300, 15: 298, 16: 705, 17: 503, 18: 495,
}
# 단계: (허용 시작 자세, 허용 오차, 목표, 초당 펄스)
MOVES = {
    'prep': (MEASURED, 60, PREP, 18.0),
    'low': (PREP, 25, LOW, 8.5),
    'rest': (LOW, 40, PREP, 6.0),
    'down': (STAND, 60, PREP, 8.0),
}
SEGMENT_S = 5.0
MAX_TRACKING_ERROR = 50
MAX_TEMPERATURE_C = 60
LOWERING_MODES = ('rest', 'down')  # 내리는 도중 멈추면 더 오래 버티므로 기준을 달리한다
LOWERING_MAX_TEMPERATURE_C = 75
MIN_BATTERY_MV = 10500
BATTERY_WAIT_S = 3.0
READ_TIMEOUT_S = 0.4
RELEASE_ATTEMPTS = 3
RELEASE_INTERVAL_S = 0.1
RELEASE_SETTLE_S = 0.5

READ_POSITION = 0x05
READ_TEMPERATURE = 0x09
READ_TORQUE = 0x0D
SET_POSITION = 0x01
STOP = 0x03
TORQUE_OFF = 0x0B  # 제조사 도구 unloadBusServo가 쓰는 값. SDK 인자로는 enable=1
UNPACK = {READ_POSITION: '<BBbh', READ_TEMPERATURE: '<BBbB', READ_TORQUE: '<BBbb'}


def say(text):
    """출력한다. PC 연결이 끊기면 BrokenPipeError가 나서 멈춤 처리로 이어진다."""
    print(text, flush=True)


class Legs:
    """보드 패킷을 다리 서보로 제한해 읽고 움직인다."""

    def __init__(self, sdk, allow_release=False):
        self.board = sdk.Board(device=DEVICE)
        self.function = sdk.PacketFunction.PACKET_FUNC_BUS_SERVO
        self.allow_release = allow_release
        self.original_write = self.board.buf_write
        self.board.buf_write = self.guarded_write
        self.board.enable_reception()
        time.sleep(0.2)

    def guarded_write(self, packet_function, data):
        """다리 서보로 가는 허용된 패킷만 보낸다."""
        data = bytes(data)
        if packet_function != self.function or not self.is_allowed(data):
            raise RuntimeError(f'차단: {packet_function} {data.hex()}')
        self.original_write(packet_function, data)

    def is_allowed(self, data):
        command = data[0]
        if command in UNPACK:
            return data[1] in LEG_IDS
        if command == TORQUE_OFF:
            return self.allow_release and data[1] in LEG_IDS
        if command == STOP:
            return set(data[2:]) <= set(LEG_IDS)
        if command == SET_POSITION:
            ids = data[4::3]
            return len(data) == 4 + 3 * data[3] and set(ids) <= set(LEG_IDS)
        return False

    def read(self, servo_id, command):
        """값 하나를 읽는다. 응답이 없거나 실패하면 None을 돌려준다."""
        queue_ = self.board.bus_servo_queue
        while not queue_.empty():
            queue_.get_nowait()
        self.board.buf_write(self.function, [command, servo_id])
        try:
            reply = struct.unpack(UNPACK[command], queue_.get(timeout=READ_TIMEOUT_S))
        except (queue.Empty, struct.error):
            return None
        if reply[0] != servo_id or reply[1] != command or reply[2] != 0:
            return None
        return reply[3]

    def read_all(self, command):
        """다리 전체 값을 읽는다. 하나라도 응답이 없으면 예외를 낸다."""
        values = {i: self.read(i, command) for i in LEG_IDS}
        missing = [i for i, value in values.items() if value is None]
        if missing:
            raise RuntimeError(f'응답 없음: {missing}')
        return values

    def battery(self):
        deadline = time.time() + BATTERY_WAIT_S
        while time.time() < deadline:
            value = self.board.get_battery()
            if value is not None:
                return value
            time.sleep(0.05)
        return None

    def move(self, targets, duration):
        positions = [[i, int(round(targets[i]))] for i in LEG_IDS]
        self.board.bus_servo_set_position(duration, positions)

    def hold(self):
        self.board.bus_servo_stop(LEG_IDS)
        time.sleep(0.1)

    def release(self):
        """토크가 꺼질 때까지 서보별로 끈다. 끝까지 켜져 있는 서보 목록을 돌려준다."""
        remaining = list(LEG_IDS)
        for _ in range(RELEASE_ATTEMPTS):
            for servo_id in remaining:
                self.board.bus_servo_enable_torque(servo_id, 1)  # 1이 힘을 푼다
                time.sleep(RELEASE_INTERVAL_S)
            time.sleep(RELEASE_SETTLE_S)
            remaining = [i for i in remaining if self.read(i, READ_TORQUE) != 0]
            if not remaining:
                break
        return remaining


def largest_difference(first, second):
    return max(abs(first[i] - second[i]) for i in LEG_IDS)


def segments_for(start, target, ticks_per_s):
    return max(1, math.ceil(
        largest_difference(start, target) / (ticks_per_s * SEGMENT_S)))


def prep_path_deviation(current):
    """측정 자세에서 prep으로 가는 직선 경로와의 최대 차이를 구한다."""
    ratio = (current[7] - MEASURED[7]) / (PREP[7] - MEASURED[7])
    ratio = min(1.0, max(0.0, ratio))
    return max(
        abs(current[i] - (MEASURED[i] + (PREP[i] - MEASURED[i]) * ratio))
        for i in LEG_IDS)


def check_start(name, current):
    """현재 자세가 이 단계의 시작 자세와 맞는지 본다. prep은 중간에 멈춘 자세도 허용한다."""
    expected, tolerance, _, _ = MOVES[name]
    difference = largest_difference(current, expected)
    if name == 'prep':
        difference = prep_path_deviation(current)
    say(f'{name}: 시작 자세와 최대 차이 {difference:.0f} (허용 {tolerance})')
    return difference <= tolerance


def run_move(legs, name, current):
    """목표까지 나누어 움직이며 위치와 온도를 감시한다."""
    _, _, target, ticks_per_s = MOVES[name]
    count = segments_for(current, target, ticks_per_s)
    say(f'{name}: {count}단계, 약 {count * SEGMENT_S:.0f}초')
    for step in range(1, count + 1):
        ratio = step / count
        command = {i: current[i] + (target[i] - current[i]) * ratio for i in LEG_IDS}
        started = time.time()
        legs.move(command, SEGMENT_S)
        time.sleep(max(0.0, SEGMENT_S - 0.8))
        actual = legs.read_all(READ_POSITION)
        error = largest_difference(actual, command)
        temperature = legs.read_all(READ_TEMPERATURE)
        hottest = max(temperature.values())
        say(f'{step}/{count} 오차 {error:.0f} 최고온도 {hottest}C')
        if error > MAX_TRACKING_ERROR:
            raise RuntimeError(f'위치 오차 초과: {error:.0f}')
        limit = LOWERING_MAX_TEMPERATURE_C if name in LOWERING_MODES else MAX_TEMPERATURE_C
        if hottest >= limit:
            raise RuntimeError(f'온도 초과: {hottest}C')
        time.sleep(max(0.0, SEGMENT_S - (time.time() - started)))
    time.sleep(1.0)
    actual = legs.read_all(READ_POSITION)
    say(f'{name}: 완료, 목표와 최대 차이 {largest_difference(actual, target)}')


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if mode not in ('check', 'release', *MOVES):
        sys.exit(f'중단: 알 수 없는 단계 {mode}')
    if not os.path.exists(DEVICE):
        sys.exit(f'중단: {DEVICE} 없음')
    running = subprocess.run(
        ['pgrep', '-f', 'lib/ros_robot_controller/ros_robot_controller'],
        capture_output=True, text=True, check=False)
    if running.stdout.strip():
        sys.exit('중단: ros_robot_controller가 실행 중')

    sys.path.insert(0, SDK_DIR)
    import ros_robot_controller_sdk as sdk

    legs = Legs(sdk, allow_release=mode == 'release')
    battery = legs.battery()
    current = legs.read_all(READ_POSITION)
    temperature = legs.read_all(READ_TEMPERATURE)
    torque = legs.read_all(READ_TORQUE)
    say(f'battery_mV={battery} 최고온도={max(temperature.values())}C '
        f'토크켜짐={sum(1 for value in torque.values() if value)}/18')
    # 내리기와 힘 빼기는 배터리가 낮거나 뜨거울 때도 해야 하므로 막지 않는다
    if mode not in (*LOWERING_MODES, 'release'):
        if battery is None or battery < MIN_BATTERY_MV:
            sys.exit(f'중단: 배터리 {battery} mV')
        if max(temperature.values()) >= MAX_TEMPERATURE_C:
            sys.exit('중단: 온도 초과')

    if mode == 'check':
        for name in MOVES:
            matches = check_start(name, current)
            target = MOVES[name][2]
            count = segments_for(current, target, MOVES[name][3])
            say(f'  시작 가능={matches}, 약 {count * SEGMENT_S:.0f}초')
        return
    if mode == 'release':
        difference = prep_path_deviation(current)
        if difference > 40:
            sys.exit(f'중단: prep 경로가 아님 (차이 {difference:.0f}). 몸이 떨어질 수 있음')
        remaining = legs.release()
        if remaining:
            sys.exit(f'실패: 토크가 꺼지지 않은 서보 {remaining}')
        say('다리 토크 18개가 꺼진 것을 확인했습니다')
        return
    if not check_start(mode, current):
        sys.exit('중단: 시작 자세가 다름. 움직이지 않았습니다')

    try:
        run_move(legs, mode, current)
    except BaseException as error:
        legs.hold()
        try:
            say(f'멈춤: {error}. 자세를 유지합니다')
        except OSError:
            pass
        raise


def finish():
    """main을 실행하고, SDK 수신 스레드를 기다리지 않고 종료한다."""
    code = 0
    try:
        main()
    except SystemExit as error:
        code = 0 if error.code in (None, 0) else 1
        if code:
            try:
                say(error.code)
            except OSError:
                pass
    except BaseException as error:
        code = 1
        try:
            say(f'실패: {error}')
        except OSError:
            pass
    try:
        sys.stdout.flush()
    except OSError:
        pass
    os._exit(code)


if __name__ == '__main__':
    finish()
