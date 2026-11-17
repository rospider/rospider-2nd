#!/usr/bin/env python3
"""깊이, 컬러, 적외선 영상을 한 장씩 받아 npz로 표준 출력에 낸다. 젯슨에서 실행한다.

구독만 한다. 젯슨에 파일을 남기지 않는다. 깊이와 컬러가 같은 화소에 맞는지 PC에서 볼 때 쓴다.

PC에서 실행:
    ssh ubuntu@192.168.55.1 "bash -c 'source /opt/ros/humble/setup.bash; \
        source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10; \
        timeout 30 python3 -'" < tools/jetson/frame_grab.py > frames.npz
"""
import io
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

TOPICS = {'depth': '/depth_cam/depth/image_raw', 'rgb': '/depth_cam/rgb/image_raw',
          'ir': '/depth_cam/ir/image'}
DTYPES = {'mono16': (np.uint16, 1), '16UC1': (np.uint16, 1), 'mono8': (np.uint8, 1),
          '8UC1': (np.uint8, 1), 'bgr8': (np.uint8, 3), 'rgb8': (np.uint8, 3)}
WAIT_S = 10.0


def main():
    rclpy.init()
    node = rclpy.create_node('rsp_frame_grab')
    got = {}

    def make_cb(key):
        def cb(msg):
            dtype, channels = DTYPES.get(msg.encoding, (None, 0))
            if dtype is None:
                got[key + '_encoding'] = np.array(msg.encoding)
                return
            shape = (msg.height, msg.width) if channels == 1 else (msg.height, msg.width, channels)
            got[key] = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(shape).copy()
            got[key + '_encoding'] = np.array(msg.encoding)
            got[key + '_stamp'] = np.array(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        return cb

    for key, topic in TOPICS.items():
        node.create_subscription(Image, topic, make_cb(key), qos_profile_sensor_data)
    end = time.monotonic() + WAIT_S
    while time.monotonic() < end and not all(k in got for k in TOPICS):
        rclpy.spin_once(node, timeout_sec=0.1)
    buf = io.BytesIO()
    np.savez_compressed(buf, **got)
    sys.stdout.buffer.write(buf.getvalue())
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
