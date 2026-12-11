#!/usr/bin/env python3
"""서보 하나에 계단 입력을 주고 위치를 빠르게 되읽어 응답을 잰다. 젯슨에서 실행한다.

**서보를 움직인다. 실행 전에 승인을 받는다.** 로봇은 받침대 위에 있고 다리가 공중에 떠 있어야 한다.
재는 것: 명령부터 움직이기 시작할 때까지의 지연, 속도(10~90 % 구간 평균과 30 ms 구간 최고), 90 % 도달 시간,
넘침, 남는 오차, 불감대.

안전 장치:
    - 한 번에 서보 하나. 나가는 패킷은 그 ID의 읽기, 위치 명령, 정지로 제한한다.
    - 다리(1~18): 한 번에 최대 120펄스(약 29도). 목표는 120~880 안, 그리고 시작 위치에서 120펄스 안.
    - 팔과 그리퍼(19~24): 최대 60펄스(약 14도). 목표는 서보에 저장된 각도 제한에서 20펄스 안쪽.
      팔은 받침대와 상관없이 하중이 걸려 있고 접힌 자세에서는 몸에 닿을 수 있으므로 방향을 사람이 확인한다.
    - 온도 65 °C 초과, 배터리 10.5 V 미만, 예상 범위 이탈, 연속 읽기 실패면 정지하고 끝낸다.
    - 드라이버(ros_robot_controller)가 포트를 쓰고 있으면 시작하지 않는다. ROS 노드를 띄우지 않는다.
    - 끝나면 시작 위치로 돌아가 힘을 건 채 둔다(다리가 공중에 있으므로 토크를 풀지 않는다).

단계:
    check <id>                              값을 읽고 계획만 출력한다. 움직이지 않는다.
    step <id> <펄스> <이동시간 ms> [반복]    갔다가 돌아오기를 반복하며 두 방향 모두 기록한다.
                                            이동시간 0은 서보 최고 속도. 펄스는 음수도 된다.
    deadband <id>                           1, 2, 3, 4, 6, 8펄스 명령에 실제로 움직이는지 본다.
    goto <id> <목표 펄스> [한 걸음 ms]       목표까지 한 걸음 최대 60펄스(팔) / 120펄스(다리)씩, 걸음마다 그 시간
                                            (기본 2000 ms)에 걸쳐 가고 그 자리에서 힘을 건 채 둔다(12/11). 걸음마다
                                            온도와 위치를 확인하고, 걸음 목표에서 30펄스 넘게 벗어나면 멈춘다.
    hold <id>                               목표를 지금 읽은 위치로 맞춘다(움직임 없음). 목표와 실제가 몇 펄스
                                            어긋난 채 서보가 계속 힘을 써서 뜨거워질 때 쓴다.

PC의 프로젝트 폴더에서 실행 (결과는 한 줄에 JSON 하나):
    ssh ubuntu@192.168.55.1 'timeout 60 python3 - check 4' < tools/jetson/servo_step_test.py
    ssh ubuntu@192.168.55.1 'timeout 60 python3 - step 4 40 0 3' < tools/jetson/servo_step_test.py \
        > data/outputs/servo_step_id4.jsonl

멈출 때: PC에서 Ctrl+C. 다음 출력 때 서보를 정지시킨다.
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
LEG_IDS = range(1, 19)
# 팔과 그리퍼: 서보에 저장된 각도 제한(2026-11-17에 읽음)에서 20펄스 안쪽. 팔은 하중이 걸려 있어 계단을 작게 한다.
ARM_RANGE = {19: (40, 960), 20: (120, 880), 21: (70, 930), 22: (100, 960), 23: (70, 930), 24: (400, 780)}
ARM_MAX_STEP_TICKS = 60
RAD_PER_TICK = 240.0 / 1000.0 * 3.141592653589793 / 180.0

MAX_STEP_TICKS = 120
MAX_DURATION_MS = 2000
MAX_REPEATS = 5
SAFE_MIN, SAFE_MAX = 120, 880
MAX_TEMPERATURE_C = 65
MIN_BATTERY_MV = 10500
ABORT_MARGIN_TICKS = 30
MAX_READ_FAILURES = 20
DEADBAND_STEPS = (1, 2, 3, 4, 6, 8)
DEADBAND_DURATION_MS = 200

BASELINE_S = 0.3
SETTLE_S = 0.8
REST_S = 0.5
READ_TIMEOUT_S = 0.05
BATTERY_WAIT_S = 3.0
MOVE_THRESHOLD_TICKS = 2
SPEED_WINDOW_S = 0.03

READ_POSITION = 0x05
READ_TEMPERATURE = 0x09
READ_TORQUE = 0x0D
SET_POSITION = 0x01
STOP = 0x03
UNPACK = {READ_POSITION: '<BBbh', READ_TEMPERATURE: '<BBbB', READ_TORQUE: '<BBbb'}


def say(text):
    """사람이 읽는 줄. '#'으로 시작해 JSON 줄과 구분한다. PC 연결이 끊기면 예외가 난다."""
    print(f'# {text}', flush=True)


def analyse(samples, command_t, start, target, duration_ms):
    """(시각, 위치) 표본에서 응답 특성을 구한다. ROS와 보드 없이 시험할 수 있다."""
    before = [p for t, p in samples if t < command_t]
    after = [(t - command_t, p) for t, p in samples if t >= command_t]
    out = {'samples': len(samples), 'target_ticks': target, 'duration_ms': duration_ms}
    if len(before) < 3 or len(after) < 5:
        out['error'] = '표본 부족'
        return out
    base = statistics.median(before)
    step = target - base
    sign = 1 if step >= 0 else -1
    periods = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
    out['read_rate_hz'] = round(1.0 / statistics.mean(periods), 1)
    out['read_period_ms_max'] = round(max(periods) * 1e3, 2)
    out['baseline_ticks'] = base
    out['baseline_noise_ticks'] = max(before) - min(before)

    # 기준 구간의 흔들림보다 커야 움직였다고 본다(실물은 정지 때도 몇 펄스 흔들림).
    threshold = max(MOVE_THRESHOLD_TICKS, max(before) - min(before) + 1)
    out['move_threshold_ticks'] = threshold
    moved = [t for t, p in after if sign * (p - base) >= threshold]
    out['latency_ms'] = round(moved[0] * 1e3, 1) if moved else None
    reach90 = [t for t, p in after if sign * (p - base) >= 0.9 * abs(step)]
    out['t90_ms'] = round(reach90[0] * 1e3, 1) if reach90 else None

    best = 0.0
    for i, (t0, p0) in enumerate(after):
        for t1, p1 in after[i + 1:]:
            if t1 - t0 >= SPEED_WINDOW_S:
                best = max(best, sign * (p1 - p0) / (t1 - t0))
                break
    out['max_speed_ticks_s'] = round(best, 1)
    out['max_speed_rad_s'] = round(best * RAD_PER_TICK, 3)
    # 짧은 구간 기울기는 위치가 1펄스 단위라 느린 이동에서 높게 치우친다. 10~90 % 구간 평균도 낸다.
    reach10 = [t for t, p in after if sign * (p - base) >= 0.1 * abs(step)]
    if reach10 and reach90 and reach90[0] > reach10[0]:
        mid = 0.8 * abs(step) / (reach90[0] - reach10[0])
        out['speed_10_90_ticks_s'] = round(mid, 1)
        out['speed_10_90_rad_s'] = round(mid * RAD_PER_TICK, 3)

    travel = [sign * (p - base) for _, p in after]
    out['overshoot_ticks'] = round(max(0.0, max(travel) - abs(step)), 1)
    tail = [p for t, p in after if t >= after[-1][0] - 0.2]
    out['final_ticks'] = round(statistics.mean(tail), 1)
    out['final_error_ticks'] = round(statistics.mean(tail) - target, 1)
    out['moved_ticks'] = round(statistics.mean(tail) - base, 1)
    return out


class Servo:
    """보드 패킷을 서보 하나의 읽기, 위치 명령, 정지로 제한한다."""

    def __init__(self, sdk, servo_id, allow_motion):
        self.servo_id = servo_id
        self.allow_motion = allow_motion
        self.board = sdk.Board(device=DEVICE)
        self.function = sdk.PacketFunction.PACKET_FUNC_BUS_SERVO
        self.original_write = self.board.buf_write
        self.board.buf_write = self.guarded_write
        self.board.enable_reception()
        self.safe_min, self.safe_max = ARM_RANGE.get(servo_id, (SAFE_MIN, SAFE_MAX))
        self.max_step = ARM_MAX_STEP_TICKS if servo_id in ARM_RANGE else MAX_STEP_TICKS
        self.low, self.high = self.safe_min, self.safe_max
        time.sleep(0.2)

    def guarded_write(self, packet_function, data):
        data = bytes(data)
        if packet_function != self.function or not self.is_allowed(data):
            raise RuntimeError(f'차단: {packet_function} {data.hex()}')
        self.original_write(packet_function, data)

    def is_allowed(self, data):
        command = data[0]
        if command in UNPACK:
            return len(data) == 2 and data[1] == self.servo_id
        if command == STOP:
            return len(data) == 3 and data[1] == 1 and data[2] == self.servo_id
        if command == SET_POSITION and self.allow_motion:
            if len(data) != 7 or data[3] != 1 or data[4] != self.servo_id:
                return False
            duration_ms, target = struct.unpack('<H', data[1:3])[0], struct.unpack('<H', data[5:7])[0]
            return duration_ms <= MAX_DURATION_MS and self.low <= target <= self.high
        return False

    def limit_to(self, start):
        """목표 범위를 시작 위치 주변으로 더 좁힌다."""
        self.low = max(self.safe_min, start - self.max_step)
        self.high = min(self.safe_max, start + self.max_step)

    def read(self, command, timeout=READ_TIMEOUT_S):
        queue_ = self.board.bus_servo_queue
        while not queue_.empty():
            queue_.get_nowait()
        self.board.buf_write(self.function, [command, self.servo_id])
        try:
            reply = struct.unpack(UNPACK[command], queue_.get(timeout=timeout))
        except (queue.Empty, struct.error):
            return None
        if reply[0] != self.servo_id or reply[1] != command or reply[2] != 0:
            return None
        return reply[3]

    def battery(self):
        deadline = time.time() + BATTERY_WAIT_S
        while time.time() < deadline:
            value = self.board.get_battery()
            if value is not None:
                return value
            time.sleep(0.05)
        return None

    def move(self, target, duration_ms):
        self.board.bus_servo_set_position(duration_ms / 1000.0, [[self.servo_id, int(target)]])

    def stop(self):
        self.board.bus_servo_stop([self.servo_id])

    def record(self, seconds, start, limit, samples):
        """정해진 시간 동안 위치를 최대한 빨리 읽는다. 범위를 벗어나거나 읽기가 계속 실패하면 예외."""
        failures = 0
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            sent = time.monotonic()
            position = self.read(READ_POSITION)
            if position is None:
                failures += 1
                if failures >= MAX_READ_FAILURES:
                    raise RuntimeError('위치 읽기 연속 실패')
                continue
            failures = 0
            samples.append(((sent + time.monotonic()) / 2.0, position))
            if abs(position - start) > limit:
                raise RuntimeError(f'예상 범위 이탈: {position} (시작 {start})')


def trial(servo, start, origin, target, duration_ms):
    """기준 구간 → 명령 → 기록. origin은 출발 위치(이탈 판정용)."""
    samples = []
    limit = abs(target - start) + abs(origin - start) + ABORT_MARGIN_TICKS
    servo.record(BASELINE_S, start, limit, samples)
    command_t = time.monotonic()
    servo.move(target, duration_ms)
    servo.record(duration_ms / 1000.0 + SETTLE_S, start, limit, samples)
    result = analyse(samples, command_t, origin, target, duration_ms)
    result['raw'] = [[round((t - command_t) * 1e3, 2), p] for t, p in samples]
    return result


def startup(servo_id, allow_motion):
    if servo_id not in LEG_IDS and servo_id not in ARM_RANGE:
        sys.exit('중단: 서보 ID는 1~24')
    if not os.path.exists(DEVICE):
        sys.exit(f'중단: {DEVICE} 없음')
    running = subprocess.run(
        ['pgrep', '-f', 'lib/ros_robot_controller/ros_robot_controller'],
        capture_output=True, text=True, check=False)
    if running.stdout.strip():
        sys.exit('중단: ros_robot_controller가 실행 중')
    sys.path.insert(0, SDK_DIR)
    import ros_robot_controller_sdk as sdk

    servo = Servo(sdk, servo_id, allow_motion)
    state = {'id': servo_id, 'position': servo.read(READ_POSITION, 0.4),
             'temperature': servo.read(READ_TEMPERATURE, 0.4),
             'torque': servo.read(READ_TORQUE, 0.4), 'battery_mV': servo.battery()}
    print(json.dumps({'start': state}), flush=True)
    if state['position'] is None:
        sys.exit('중단: 서보 응답 없음')
    return servo, state


def check_limits(servo, state, targets):
    if state['temperature'] is None or state['temperature'] > MAX_TEMPERATURE_C:
        sys.exit(f'중단: 온도 {state["temperature"]} °C')
    if state['battery_mV'] is None or state['battery_mV'] < MIN_BATTERY_MV:
        sys.exit(f'중단: 배터리 {state["battery_mV"]} mV')
    for target in targets:
        if not servo.low <= target <= servo.high:
            sys.exit(f'중단: 목표 {target}이 허용 범위 {servo.low}~{servo.high} 밖')


def run(servo, start, moves):
    """moves: (이름, 목표, 이동시간 ms) 목록. 목표가 시작 위치면 돌아오는 동작."""
    origin = start
    try:
        for name, target, duration_ms in moves:
            temperature = servo.read(READ_TEMPERATURE, 0.4)
            if temperature is None or temperature > MAX_TEMPERATURE_C:
                raise RuntimeError(f'온도 {temperature} °C')
            result = trial(servo, start, origin, target, duration_ms)
            result.update(name=name, temperature=temperature)
            print(json.dumps(result), flush=True)
            say(f'{name}: 지연 {result.get("latency_ms")} ms, 속도 {result.get("speed_10_90_rad_s")} rad/s, '
                f'움직임 {result.get("moved_ticks")}펄스, 오차 {result.get("final_error_ticks")}')
            origin = target
            time.sleep(REST_S)
    except (RuntimeError, KeyboardInterrupt, BrokenPipeError) as exc:
        servo.stop()
        sys.stderr.write(f'정지: {exc!r}\n')
        os._exit(1)
    servo.move(start, 1000)
    time.sleep(1.3)
    print(json.dumps({'end': {'position': servo.read(READ_POSITION, 0.4),
                              'temperature': servo.read(READ_TEMPERATURE, 0.4),
                              'battery_mV': servo.battery()}}), flush=True)


def goto(servo, start, target, step_ms):
    """목표까지 걸음으로 나눠 천천히 가서 힘을 건 채 둔다."""
    position = start
    try:
        while position != target:
            temperature = servo.read(READ_TEMPERATURE, 0.4)
            if temperature is None or temperature > MAX_TEMPERATURE_C:
                raise RuntimeError(f'온도 {temperature} °C')
            servo.limit_to(position)
            nxt = max(servo.low, min(servo.high, target))
            if nxt == position:
                raise RuntimeError(f'더 갈 수 없음: {position} (허용 {servo.safe_min}~{servo.safe_max})')
            servo.move(nxt, step_ms)
            time.sleep(step_ms / 1000.0 + 0.4)
            now = servo.read(READ_POSITION, 0.4)
            print(json.dumps({'step_target': nxt, 'position': now, 'temperature': temperature}), flush=True)
            if now is None or abs(now - nxt) > ABORT_MARGIN_TICKS:
                raise RuntimeError(f'걸음 목표 {nxt}에서 벗어남: {now}')
            position = nxt
    except (RuntimeError, KeyboardInterrupt, BrokenPipeError) as exc:
        servo.stop()
        sys.stderr.write(f'정지: {exc!r}\n')
        os._exit(1)
    print(json.dumps({'end': {'position': servo.read(READ_POSITION, 0.4),
                              'temperature': servo.read(READ_TEMPERATURE, 0.4),
                              'battery_mV': servo.battery()}}), flush=True)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('check', 'step', 'deadband', 'hold', 'goto'):
        sys.exit(__doc__)
    mode, servo_id = sys.argv[1], int(sys.argv[2])
    if mode == 'step':
        if len(sys.argv) < 5:
            sys.exit('사용법: step <id> <펄스> <이동시간 ms> [반복]')
        ticks, duration_ms = int(sys.argv[3]), int(sys.argv[4])
        repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        if not 1 <= abs(ticks) <= MAX_STEP_TICKS:
            sys.exit(f'중단: 펄스는 ±1~{MAX_STEP_TICKS}')
        if not 0 <= duration_ms <= MAX_DURATION_MS:
            sys.exit(f'중단: 이동시간은 0~{MAX_DURATION_MS} ms')
        if not 1 <= repeats <= MAX_REPEATS:
            sys.exit(f'중단: 반복은 1~{MAX_REPEATS}')

    if mode == 'goto':
        if len(sys.argv) < 4:
            sys.exit('사용법: goto <id> <목표 펄스> [한 걸음 ms]')
        goal = int(sys.argv[3])
        step_ms = int(sys.argv[4]) if len(sys.argv) > 4 else MAX_DURATION_MS
        if not 200 <= step_ms <= MAX_DURATION_MS:
            sys.exit(f'중단: 한 걸음 시간은 200~{MAX_DURATION_MS} ms')

    servo, state = startup(servo_id, allow_motion=mode != 'check')
    start = state['position']
    servo.limit_to(start)
    if mode == 'check':
        say(f'움직이지 않음. 허용 목표 범위 {servo.low}~{servo.high}, 온도 한계 {MAX_TEMPERATURE_C} °C, '
            f'배터리 하한 {MIN_BATTERY_MV} mV')
    elif mode == 'hold':
        # 목표를 지금 위치로 맞춘다. 목표와 실제가 어긋난 채 계속 힘을 써서 뜨거워질 때 쓴다.
        servo.move(start, 200)
        time.sleep(0.5)
        print(json.dumps({'end': {'position': servo.read(READ_POSITION, 0.4),
                                  'temperature': servo.read(READ_TEMPERATURE, 0.4)}}), flush=True)
    elif mode == 'goto':
        if not servo.safe_min <= goal <= servo.safe_max:
            sys.exit(f'중단: 목표 {goal}이 허용 범위 {servo.safe_min}~{servo.safe_max} 밖')
        if not servo.safe_min <= start <= servo.safe_max:
            sys.exit(f'중단: 시작 위치 {start}가 허용 범위 {servo.safe_min}~{servo.safe_max} 밖')
        check_limits(servo, state, [])
        goto(servo, start, goal, step_ms)
    elif mode == 'step':
        check_limits(servo, state, [start + ticks])
        moves = []
        for n in range(repeats):
            moves += [(f'go{n + 1}', start + ticks, duration_ms), (f'back{n + 1}', start, duration_ms)]
        run(servo, start, moves)
    else:
        sign = 1 if start < 500 else -1
        check_limits(servo, state, [start + sign * max(DEADBAND_STEPS)])
        moves = []
        for n in DEADBAND_STEPS:
            moves += [(f'deadband+{n}', start + sign * n, DEADBAND_DURATION_MS),
                      (f'deadband-{n}', start, DEADBAND_DURATION_MS)]
        run(servo, start, moves)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
