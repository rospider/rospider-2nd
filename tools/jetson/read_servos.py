#!/usr/bin/env python3
"""ROSpider 버스 서보 값을 읽기만 한다. 젯슨에서 실행한다.

보드로 나가는 패킷을 아래 읽기 명령으로 제한한다. 위치, 토크, 설정 명령은 예외를 내고 보내지 않는다.
ROS 노드를 띄우지 않으므로 대기 중인 init_pose를 풀지 않는다.

PC에서 실행 (젯슨에 파일을 남기지 않음):
    ssh ubuntu@192.168.55.1 'timeout 60 python3 -' < tools/jetson/read_servos.py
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
SERVO_IDS = range(1, 25)
TIMEOUT_S = 0.4
BATTERY_WAIT_S = 3.0

READ_POSITION = 0x05
READ_VOLTAGE = 0x07
READ_TEMPERATURE = 0x09
READ_TORQUE = 0x0D
ALLOWED_COMMANDS = {READ_POSITION, READ_VOLTAGE, READ_TEMPERATURE, READ_TORQUE}
UNPACK = {
    READ_POSITION: '<BBbh',
    READ_VOLTAGE: '<BBbH',
    READ_TEMPERATURE: '<BBbB',
    READ_TORQUE: '<BBbb',
}

JOINTS = {
    1: 'tibia_LF', 2: 'tibia_RF', 3: 'femur_LF', 4: 'femur_RF',
    5: 'coxa_LF', 6: 'coxa_RF', 7: 'tibia_LM', 8: 'tibia_RM',
    9: 'femur_LM', 10: 'femur_RM', 11: 'coxa_LM', 12: 'coxa_RM',
    13: 'tibia_LR', 14: 'tibia_RR', 15: 'femur_LR', 16: 'femur_RR',
    17: 'coxa_LR', 18: 'coxa_RR', 19: 'arm_joint1', 20: 'arm_joint2',
    21: 'arm_joint3', 22: 'arm_joint4', 23: 'arm_joint5', 24: 'gripper',
}


def abort_if_unsafe():
    """드라이버가 포트를 쓰고 있거나 보드가 없으면 시작하지 않는다."""
    if not os.path.exists(DEVICE):
        sys.exit(f'중단: {DEVICE} 없음')
    running = subprocess.run(
        ['pgrep', '-f', 'lib/ros_robot_controller/ros_robot_controller'],
        capture_output=True, text=True, check=False)
    if running.stdout.strip():
        sys.exit('중단: ros_robot_controller가 실행 중')


def read_value(board, function, servo_id, command):
    """값 하나를 읽는다. 응답이 없거나 실패하면 None을 돌려준다."""
    while not board.bus_servo_queue.empty():
        board.bus_servo_queue.get_nowait()
    board.buf_write(function, [command, servo_id])
    try:
        data = board.bus_servo_queue.get(timeout=TIMEOUT_S)
        reply_id, reply_command, status, value = struct.unpack(
            UNPACK[command], data)
    except (queue.Empty, struct.error):
        return None
    if reply_id != servo_id or reply_command != command or status != 0:
        return None
    return value


def read_battery(board):
    """보드가 보내는 배터리 값을 기다린다. 패킷을 보내지 않는다."""
    deadline = time.time() + BATTERY_WAIT_S
    while time.time() < deadline:
        value = board.get_battery()
        if value is not None:
            return value
        time.sleep(0.05)
    return None


def main():
    abort_if_unsafe()
    sys.path.insert(0, SDK_DIR)
    import ros_robot_controller_sdk as sdk

    board = sdk.Board(device=DEVICE)
    function = sdk.PacketFunction.PACKET_FUNC_BUS_SERVO
    original_write = board.buf_write

    def guarded_write(packet_function, data):
        if packet_function != function or data[0] not in ALLOWED_COMMANDS:
            raise RuntimeError(f'차단: {packet_function} {data}')
        original_write(packet_function, data)

    board.buf_write = guarded_write
    board.enable_reception()
    time.sleep(0.2)

    print(f'battery_mV {read_battery(board)}')
    print('id joint position voltage_mV temp_C torque')
    missing = []
    for servo_id in SERVO_IDS:
        position = read_value(board, function, servo_id, READ_POSITION)
        if position is None:
            missing.append(servo_id)
            print(f'{servo_id} {JOINTS[servo_id]} NO_REPLY - - -')
            continue
        voltage = read_value(board, function, servo_id, READ_VOLTAGE)
        temperature = read_value(board, function, servo_id, READ_TEMPERATURE)
        torque = read_value(board, function, servo_id, READ_TORQUE)
        print(f'{servo_id} {JOINTS[servo_id]} {position} {voltage} '
              f'{temperature} {torque}')
    print(f'replied {len(SERVO_IDS) - len(missing)}/{len(SERVO_IDS)} '
          f'missing {missing}')
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
