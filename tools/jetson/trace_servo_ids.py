#!/usr/bin/env python3
"""다리 서보 ID와 실제 장착 위치가 맞는지 확인한다. 읽기만 한다. 젯슨에서 실행한다.

사용 순서
  1. 로봇을 바닥에 낮게 앉히고 다리 토크를 끈다 (이 스크립트는 토크를 바꾸지 않는다).
  2. 실행하면 다리 서보 18개 위치를 기준값으로 읽는다.
  3. 사람이 관절 하나를 손으로 조금 돌리면, 기준값에서 THRESHOLD 이상 바뀐 ID를 출력한다.
     출력된 이름이 손으로 돌린 관절과 같으면 그 서보는 맞게 장착된 것이다.
  4. 손을 떼고 다음 관절로 넘어간다. 기준값은 움직임이 멈추면 자동으로 갱신된다.

보드로 나가는 패킷은 위치 읽기(0x05)로 제한한다. 드라이버가 실행 중이면 시작하지 않는다.

PC에서 실행 (젯슨에 파일을 남기지 않음, 기본 300초):
    ssh ubuntu@192.168.55.1 'timeout 320 python3 - 300' < tools/jetson/trace_servo_ids.py
"""
import os
import queue
import struct
import subprocess
import sys
import time

SDK_DIR = os.path.expanduser(
    '~/ros2_ws/src/driver/ros_robot_controller/ros_robot_controller')
DEVICE = '/dev/rrc'
LEG_IDS = range(1, 19)
TIMEOUT_S = 0.3
THRESHOLD = 15          # 펄스. 0.24 도/펄스 이므로 약 3.6 도
SETTLE_S = 1.5          # 이 시간 동안 변화가 없으면 기준값 갱신
READ_POSITION = 0x05

# 공식 config.py 기준 물리 배치. 삼각보행 묶음: A = LF, RM, LR / B = RF, LM, RR
JOINTS = {
    5: 'LF coxa', 3: 'LF femur', 1: 'LF tibia',
    6: 'RF coxa', 4: 'RF femur', 2: 'RF tibia',
    11: 'LM coxa', 9: 'LM femur', 7: 'LM tibia',
    12: 'RM coxa', 10: 'RM femur', 8: 'RM tibia',
    17: 'LR coxa', 15: 'LR femur', 13: 'LR tibia',
    18: 'RR coxa', 16: 'RR femur', 14: 'RR tibia',
}


def finish(code, message=''):
    if message:
        print(message)
    sys.stdout.flush()
    os._exit(code)


def abort_if_unsafe():
    if not os.path.exists(DEVICE):
        finish(1, f'중단: {DEVICE} 없음')
    running = subprocess.run(
        ['pgrep', '-f', 'lib/ros_robot_controller/ros_robot_controller'],
        capture_output=True, text=True, check=False)
    if running.stdout.strip():
        finish(1, '중단: ros_robot_controller가 실행 중')


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
    abort_if_unsafe()
    sys.path.insert(0, SDK_DIR)
    import ros_robot_controller_sdk as sdk

    board = sdk.Board(device=DEVICE)
    function = sdk.PacketFunction.PACKET_FUNC_BUS_SERVO
    original_write = board.buf_write

    def guarded_write(packet_function, data):
        if packet_function != function or data[0] != READ_POSITION:
            raise RuntimeError(f'차단: {packet_function} {data}')
        original_write(packet_function, data)

    board.buf_write = guarded_write
    board.enable_reception()
    time.sleep(0.2)

    def read(servo_id):
        while not board.bus_servo_queue.empty():
            board.bus_servo_queue.get_nowait()
        board.buf_write(function, [READ_POSITION, servo_id])
        try:
            rid, cmd, status, value = struct.unpack(
                '<BBbh', board.bus_servo_queue.get(timeout=TIMEOUT_S))
        except (queue.Empty, struct.error):
            return None
        return value if rid == servo_id and cmd == READ_POSITION and status == 0 else None

    def snapshot():
        return {i: read(i) for i in LEG_IDS}

    base = snapshot()
    missing = [i for i, v in base.items() if v is None]
    print('기준값', ' '.join(f'{i}:{base[i]}' for i in LEG_IDS))
    print(f'무응답 {missing}' if missing else '다리 18개 모두 응답')
    print('관절 하나씩 손으로 돌려 주세요. Ctrl+C 로 종료.')
    sys.stdout.flush()

    reported = set()
    last_change = time.time()
    deadline = time.time() + duration
    while time.time() < deadline:
        now = snapshot()
        moved = [i for i in LEG_IDS
                 if now[i] is not None and base[i] is not None
                 and abs(now[i] - base[i]) >= THRESHOLD]
        new = [i for i in moved if i not in reported]
        if new:
            last_change = time.time()
            for i in new:
                print(f'{time.strftime("%H:%M:%S")} 변화 ID {i:2d} = {JOINTS[i]:9s} '
                      f'{base[i]} -> {now[i]} ({now[i] - base[i]:+d})')
            reported.update(new)
            sys.stdout.flush()
        elif moved:
            last_change = time.time()
        elif reported and time.time() - last_change > SETTLE_S:
            base = now
            reported.clear()
            print('-- 기준값 갱신')
            sys.stdout.flush()
        lost = [i for i in LEG_IDS if now[i] is None and base[i] is not None]
        if lost:
            print(f'무응답 발생 {lost}')
    finish(0, '시간 종료')


if __name__ == '__main__':
    main()
