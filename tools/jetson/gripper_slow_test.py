#!/usr/bin/env python3
"""그리퍼(ID 24)만 지정한 펄스를 지정한 시간에 움직이는 1단계 시험. 젯슨에서 실행한다.

기본은 10펄스(약 2.4도)를 10초에 움직인다. 인자로 펄스와 초를 줄 수 있고,
펄스 100, 초당 5펄스까지만 허용한다.

나가는 패킷은 ID 24의 읽기, 위치, 정지, 토크 해제로 제한한다. ROS 노드를 띄우지 않는다.
끝나면 토크를 꺼서 시작 때의 상태로 돌린다.

PC의 프로젝트 폴더에서 실행:
    ssh ubuntu@192.168.55.1 'timeout 40 python3 - 60 15' < tools/jetson/gripper_slow_test.py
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
SERVO_ID = 24
STEP_TICKS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
DURATION_S = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
MAX_STEP_TICKS = 100
MAX_TICKS_PER_S = 5.0
MAX_DURATION_S = 30.0
MONITOR_S = int(DURATION_S) + 3
SAFE_MIN, SAFE_MAX = 100, 900
ABORT_DRIFT_TICKS = STEP_TICKS + 20
READ_TIMEOUT_S = 0.4

READ_POSITION = 0x05
READ_TEMPERATURE = 0x09
READ_TORQUE = 0x0D
SET_POSITION = 0x01
STOP = 0x03
TORQUE_OFF = 0x0B  # 제조사 도구 unloadBusServo가 쓰는 값. SDK 인자로는 enable=1
UNPACK = {READ_POSITION: '<BBbh', READ_TEMPERATURE: '<BBbB', READ_TORQUE: '<BBbb'}


def read_value(board, function, command):
    """값 하나를 읽는다. 응답이 없거나 실패하면 None을 돌려준다."""
    while not board.bus_servo_queue.empty():
        board.bus_servo_queue.get_nowait()
    board.buf_write(function, [command, SERVO_ID])
    try:
        reply = struct.unpack(
            UNPACK[command], board.bus_servo_queue.get(timeout=READ_TIMEOUT_S))
    except (queue.Empty, struct.error):
        return None
    if reply[0] != SERVO_ID or reply[1] != command or reply[2] != 0:
        return None
    return reply[3]


def release(board):
    """정지 후 토크를 끈다."""
    board.bus_servo_stop([SERVO_ID])
    time.sleep(0.1)
    board.bus_servo_enable_torque(SERVO_ID, 1)  # 1이 힘을 푼다
    time.sleep(0.1)


def main():
    if not 1 <= STEP_TICKS <= MAX_STEP_TICKS:
        sys.exit(f'중단: 펄스는 1~{MAX_STEP_TICKS}')
    if not 0 < DURATION_S <= MAX_DURATION_S:
        sys.exit(f'중단: 시간은 0~{MAX_DURATION_S:.0f}초')
    if STEP_TICKS / DURATION_S > MAX_TICKS_PER_S:
        sys.exit(f'중단: 초당 {MAX_TICKS_PER_S:.0f}펄스 초과')
    if not os.path.exists(DEVICE):
        sys.exit(f'중단: {DEVICE} 없음')
    running = subprocess.run(
        ['pgrep', '-f', 'lib/ros_robot_controller/ros_robot_controller'],
        capture_output=True, text=True, check=False)
    if running.stdout.strip():
        sys.exit('중단: ros_robot_controller가 실행 중')

    sys.path.insert(0, SDK_DIR)
    import ros_robot_controller_sdk as sdk

    board = sdk.Board(device=DEVICE)
    function = sdk.PacketFunction.PACKET_FUNC_BUS_SERVO
    original_write = board.buf_write

    def guarded_write(packet_function, data):
        data = bytes(data)
        allowed = packet_function == function and (
            (data[0] in UNPACK and data[1] == SERVO_ID)
            or (data[0] == TORQUE_OFF and data[1] == SERVO_ID)
            or (data[0] == STOP and data[1] == 1 and data[2] == SERVO_ID)
            or (data[0] == SET_POSITION and data[3] == 1
                and data[4] == SERVO_ID and len(data) == 7))
        if not allowed:
            raise RuntimeError(f'차단: {packet_function} {data.hex()}')
        original_write(packet_function, data)

    board.buf_write = guarded_write
    board.enable_reception()
    time.sleep(0.2)

    start = read_value(board, function, READ_POSITION)
    temperature = read_value(board, function, READ_TEMPERATURE)
    torque = read_value(board, function, READ_TORQUE)
    print(f'start position={start} temp={temperature} torque={torque}', flush=True)
    if start is None:
        sys.exit('중단: 그리퍼 응답 없음')
    if not SAFE_MIN <= start <= SAFE_MAX:
        sys.exit(f'중단: 시작 위치가 범위 밖 ({start})')
    if torque != 0:
        sys.exit(f'중단: 토크가 이미 켜져 있음 ({torque})')

    target = start + STEP_TICKS if start < 500 else start - STEP_TICKS
    print(f'target={target} duration={DURATION_S}s', flush=True)
    board.bus_servo_set_position(DURATION_S, [[SERVO_ID, target]])

    t0 = time.time()
    try:
        for _ in range(MONITOR_S):
            time.sleep(1.0)
            position = read_value(board, function, READ_POSITION)
            print(f't={time.time() - t0:5.1f}s position={position}', flush=True)
            if position is not None and abs(position - start) > ABORT_DRIFT_TICKS:
                print('중단: 예상 범위를 벗어남', flush=True)
                break
    finally:
        release(board)

    final = read_value(board, function, READ_POSITION)
    torque = read_value(board, function, READ_TORQUE)
    print(f'end position={final} torque={torque}', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
