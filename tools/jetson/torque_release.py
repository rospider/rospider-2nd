#!/usr/bin/env python3
"""지정한 다리 서보의 토크를 풀거나 다시 건다. 위치 명령은 보내지 않는다. 젯슨에서 실행한다.

  release: 0x0B (힘 풀림, 제조사 unloadBusServo 와 같은 값)
  hold   : 0x0C (현재 자리에서 힘 걸림)
보낸 뒤 토크 상태(0x0D)를 다시 읽어 확인한다. 다리 ID 1~18을 받는다.
팔과 그리퍼(19~24)는 `--arm`을 붙일 때만 받는다(12/11). 팔은 힘이 풀리면 무게로 넘어가므로,
사람이 그 링크를 손으로 잡은 뒤에 푼다.
드라이버(ros_robot_controller)가 실행 중이면 포트가 겹치므로 시작하지 않는다.

PC에서 실행:
    ssh ubuntu@192.168.55.1 'timeout 30 python3 - release 5 3 1' < tools/jetson/torque_release.py
    ssh ubuntu@192.168.55.1 'timeout 30 python3 - --arm release 22' < tools/jetson/torque_release.py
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
TIMEOUT_S = 0.4
READ_POSITION, READ_TORQUE = 0x05, 0x0D
MODES = {'release': 0x0B, 'hold': 0x0C}
ALLOWED = {READ_POSITION, READ_TORQUE, *MODES.values()}


def finish(code, message=''):
    if message:
        print(message)
    sys.stdout.flush()
    os._exit(code)


def main():
    args = sys.argv[1:]
    arm_ok = '--arm' in args
    args = [a for a in args if a != '--arm']
    if len(args) < 2 or args[0] not in MODES:
        finish(1, '사용법: [--arm] release|hold ID [ID ...]')
    mode = args[0]
    ids = [int(x) for x in args[1:]]
    top = 24 if arm_ok else 18
    if any(not 1 <= i <= top for i in ids):
        finish(1, '중단: 다리 ID 1~18만 허용 (팔 19~24는 --arm)')
    if not os.path.exists(DEVICE):
        finish(1, f'중단: {DEVICE} 없음')
    running = subprocess.run(
        ['pgrep', '-f', 'lib/ros_robot_controller/ros_robot_controller'],
        capture_output=True, text=True, check=False)
    if running.stdout.strip():
        finish(1, '중단: ros_robot_controller가 실행 중')

    sys.path.insert(0, SDK_DIR)
    import ros_robot_controller_sdk as sdk
    board = sdk.Board(device=DEVICE)
    function = sdk.PacketFunction.PACKET_FUNC_BUS_SERVO
    original_write = board.buf_write

    def guarded_write(packet_function, data):
        if packet_function != function or data[0] not in ALLOWED:
            raise RuntimeError(f'차단: {packet_function} {data}')
        original_write(packet_function, data)

    board.buf_write = guarded_write
    board.enable_reception()
    time.sleep(0.2)

    def read(servo_id, command, fmt):
        while not board.bus_servo_queue.empty():
            board.bus_servo_queue.get_nowait()
        board.buf_write(function, [command, servo_id])
        try:
            rid, cmd, status, value = struct.unpack(
                fmt, board.bus_servo_queue.get(timeout=TIMEOUT_S))
        except (queue.Empty, struct.error):
            return None
        return value if rid == servo_id and cmd == command and status == 0 else None

    failed = []
    for servo_id in ids:
        before = read(servo_id, READ_POSITION, '<BBbh')
        board.buf_write(function, [MODES[mode], servo_id])
        time.sleep(0.05)
        torque = read(servo_id, READ_TORQUE, '<BBbb')
        after = read(servo_id, READ_POSITION, '<BBbh')
        ok = torque == (0 if mode == 'release' else 1)
        if not ok:
            failed.append(servo_id)
        print(f'ID {servo_id:2d} 위치 {before} -> {after} 토크 {torque} '
              f'{"확인" if ok else "확인 실패"}')
    finish(1 if failed else 0, f'실패 {failed}' if failed else f'{mode} 완료 {ids}')


if __name__ == '__main__':
    main()
