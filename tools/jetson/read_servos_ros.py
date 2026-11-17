#!/usr/bin/env python3
"""드라이버(ros_robot_controller)가 떠 있을 때 서보 값을 서비스로 한 번씩 읽는다. 젯슨에서 실행한다.

드라이버가 포트를 잡고 있으면 read_servos.py를 쓸 수 없으므로, 공식 서비스
/ros_robot_controller/bus_servo/get_state 로 읽는다. 읽기만 하며 서보는 움직이지 않는다.

**get_voltage와 get_torque_state는 절대 켜지 않는다.** 공식 노드가 SDK에 없는 함수
(bus_servo_read_voltage, bus_servo_read_torque)를 불러 드라이버가 죽는다(2026-11-06 사고).
여기서는 ID, 위치, 온도, 오프셋, 각도 제한만 읽는다. 한 번에 서보 하나씩, 사이를 띄워 부른다.
응답이 제한 시간 안에 없으면 드라이버가 막혔을 수 있으므로 즉시 중단한다.

PC에서 실행 (인자: 읽는 횟수, 읽기 사이 간격[초]. 기본은 한 번):
    ssh ubuntu@192.168.55.1 "bash -c 'source /opt/ros/humble/setup.bash; \
        source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10; \
        timeout 120 python3 - 1 0'" < tools/jetson/read_servos_ros.py

한 줄에 한 번 읽은 결과(JSON)를 낸다. 온도 추이를 볼 때는 간격을 길게(분 단위) 잡는다.
잦은 읽기는 드라이버 수신 스레드 정지(2026-11-06)와 관련됐을 수 있다.
"""
import json
import sys
import time

import rclpy
from ros_robot_controller_msgs.msg import GetBusServoCmd
from ros_robot_controller_msgs.srv import GetBusServoState

SERVICE = '/ros_robot_controller/bus_servo/get_state'
SERVO_IDS = range(1, 25)
CALL_TIMEOUT_S = 3.0
GAP_S = 0.15
PASSES = int(sys.argv[1]) if len(sys.argv) > 1 else 1
INTERVAL_S = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
FIELDS = ('get_position', 'get_temperature', 'get_offset', 'get_position_limit')
FORBIDDEN = ('get_voltage', 'get_torque_state')


def main():
    rclpy.init()
    node = rclpy.create_node('rsp_read_servos')
    client = node.create_client(GetBusServoState, SERVICE)
    if not client.wait_for_service(timeout_sec=5.0):
        sys.exit('중단: 서비스 없음')
    for n in range(PASSES):
        if n:
            time.sleep(INTERVAL_S)
        with open('/proc/uptime') as f:
            uptime_s = float(f.read().split()[0])
        rows = []
        for servo_id in SERVO_IDS:
            cmd = GetBusServoCmd(id=servo_id)
            for field in FIELDS:
                setattr(cmd, field, 1)
            assert not any(getattr(cmd, f) for f in FORBIDDEN)
            start = time.monotonic()
            future = client.call_async(GetBusServoState.Request(cmd=[cmd]))
            rclpy.spin_until_future_complete(node, future, timeout_sec=CALL_TIMEOUT_S)
            elapsed = time.monotonic() - start
            if not future.done():
                rows.append({'id': servo_id, 'error': 'timeout'})
                print(json.dumps({'uptime_s': round(uptime_s, 1), 'servos': rows},
                                 ensure_ascii=False), flush=True)
                sys.exit(f'중단: ID {servo_id} 응답 없음({CALL_TIMEOUT_S}s). 드라이버 상태를 확인할 것')
            state = future.result().state[0]
            rows.append({
                'id': servo_id,
                'position': list(state.position),
                'temperature': list(state.temperature),
                'offset': list(state.offset),
                'position_limit': list(state.position_limit),
                'call_ms': round(elapsed * 1e3, 1),
            })
            time.sleep(GAP_S)
        print(json.dumps({'uptime_s': round(uptime_s, 1), 'servos': rows},
                         ensure_ascii=False), flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
