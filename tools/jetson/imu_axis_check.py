#!/usr/bin/env python3
"""로봇을 손으로 기울일 때 IMU가 어느 축으로 반응하는지 본다. 젯슨에서 실행한다.

구독만 한다. 서보는 움직이지 않는다. 사람이 로봇을 손으로 들어야 하므로 승인이 필요하다.
순서(화면 안내를 따른다): 가만히 → 앞쪽을 3~5 cm 들기 → 내려놓기 → 왼쪽을 3~5 cm 들기 → 내려놓기.

판정: 가속도계는 정지 때 위쪽(+z)으로 중력 크기를 낸다. 앞을 들면 base_link의 x 성분이,
왼쪽을 들면 y 성분이 양으로 가야 한다. URDF의 장착 회전(base_link ← imu_link, 요 -90도)을 적용한
값으로 판정하고, imu_link 원래 축의 변화도 함께 낸다.

PC에서 실행:
    ssh ubuntu@192.168.55.1 "bash -c 'source /opt/ros/humble/setup.bash; \
        source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10; \
        timeout 90 python3 -'" < tools/jetson/imu_axis_check.py
"""
import json
import math
import sys
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

TOPIC = sys.argv[1] if len(sys.argv) > 1 else '/ros_robot_controller/imu_raw'
MOUNT_YAW_DEG = -90.0  # base_link ← imu_link (URDF, 2026-11-17에 /tf_static으로 확인)
PHASES = (('still', '가만히 둡니다', 6.0), ('front', '앞쪽을 3~5 cm 들고 그대로 있습니다', 10.0),
          ('rest1', '내려놓습니다', 6.0), ('left', '왼쪽을 3~5 cm 들고 그대로 있습니다', 10.0),
          ('rest2', '내려놓습니다', 5.0))
SKIP_S = 3.0  # 각 단계의 처음 몇 초는 움직이는 중이라 버린다
MIN_TILT_DEG = 2.0


def to_base(v):
    """imu_link의 벡터를 base_link로 돌린다."""
    c, s = math.cos(math.radians(MOUNT_YAW_DEG)), math.sin(math.radians(MOUNT_YAW_DEG))
    return [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]


def judge(still, lifted, axis):
    """기울인 단계의 평균 가속도로 판정한다. axis는 base_link에서 양으로 가야 하는 축(0=x, 1=y)."""
    delta_imu = [b - a for a, b in zip(still, lifted)]
    delta_base = to_base(delta_imu)
    norm = math.sqrt(sum(v * v for v in still)) or 1.0
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, math.hypot(delta_base[0], delta_base[1]) / norm))))
    other = 1 - axis
    if tilt < MIN_TILT_DEG:
        verdict = '판정 불가: 기울기가 너무 작음'
    elif abs(delta_base[axis]) < 2 * abs(delta_base[other]):
        verdict = '불일치: 다른 축이 함께 크게 변함(장착 회전이 다르거나 비스듬히 들었음)'
    elif delta_base[axis] > 0:
        verdict = '일치'
    else:
        verdict = '불일치: 부호 반대'
    return {'delta_imu_link': [round(v, 3) for v in delta_imu],
            'delta_base_link': [round(v, 3) for v in delta_base],
            'tilt_deg': round(tilt, 2), 'verdict': verdict}


def main():
    rclpy.init()
    node = rclpy.create_node('rsp_imu_axis_check')
    bucket = []
    node.create_subscription(
        Imu, TOPIC, lambda m: bucket.append(
            (time.monotonic(), m.linear_acceleration.x, m.linear_acceleration.y,
             m.linear_acceleration.z, m.angular_velocity.x, m.angular_velocity.y,
             m.angular_velocity.z)), qos_profile_sensor_data)
    means = {}
    for name, text, seconds in PHASES:
        print(f'# [{name}] {text} ({seconds:.0f}초)', flush=True)
        start = time.monotonic()
        bucket.clear()
        while time.monotonic() - start < seconds:
            rclpy.spin_once(node, timeout_sec=0.05)
        rows = [r for r in bucket if r[0] - start >= min(SKIP_S, seconds / 2)]
        if not rows:
            sys.exit(f'중단: {TOPIC}에서 메시지가 오지 않음')
        means[name] = [sum(r[k] for r in rows) / len(rows) for k in range(1, 4)]
    result = {'topic': TOPIC, 'mount_yaw_deg': MOUNT_YAW_DEG,
              'accel_mean_imu_link': {k: [round(v, 3) for v in m] for k, m in means.items()},
              'front_up': judge(means['still'], means['front'], 0),
              'left_up': judge(means['rest1'], means['left'], 1)}
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
