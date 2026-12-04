"""ROS 2 node: the arm camera of the simulator (rl/scripts/sim_live.py with RSP_ARM_CAM=1,
docs/design/site-plan.md S4), published as the robot's camera topics.

The simulator renders the arm camera (on link4 where the URDF has depth_cam_frame; 640 x 400, 73.8 deg
across) a few times a second and sends each frame over TCP (images do not fit the UDP link):

  b"RSPI" + uint32 json length + uint32 colour length + uint32 depth length + json + colour + depth
  json: {"t": simulator time [s], "w", "h", "fx", "fy", "cx", "cy"}; colour: JPEG (BGR); depth: PNG,
  uint16 millimetres (0 = no value)

  outputs  depth_cam/rgb/image_raw (bgr8), depth_cam/depth/image_raw (16UC1, mm), and their
           camera_info; frame depth_cam_frame (optical: x right, y down, z forward), stamped with
           the simulator time on the ROS clock (sim_bridge's T0)
Parameter: port [47011] (this node listens; the simulator connects).
"""
from __future__ import annotations

import json
import socket
import struct
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

T0 = 100.0        # as sim_bridge: simulator time 0 on the ROS clock


def _recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


class SimCamera(Node):
    def __init__(self):
        super().__init__("sim_camera")
        self.declare_parameter("port", 47011)
        self.frame = "depth_cam_frame"
        self.pub_rgb = self.create_publisher(Image, "depth_cam/rgb/image_raw", 2)
        self.pub_depth = self.create_publisher(Image, "depth_cam/depth/image_raw", 2)
        self.pub_rgb_info = self.create_publisher(CameraInfo, "depth_cam/rgb/camera_info", 2)
        self.pub_depth_info = self.create_publisher(CameraInfo, "depth_cam/depth/camera_info", 2)
        self.frames = 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", int(self.get_parameter("port").value)))
        srv.listen(1)
        while rclpy.ok():
            conn, addr = srv.accept()
            self.get_logger().info(f"simulator camera connected from {addr}")
            try:
                while True:
                    head = _recv_exact(conn, 16)
                    if head[:4] != b"RSPI":
                        raise ConnectionError("bad frame")
                    nj, nc, nd = struct.unpack("<3I", head[4:16])
                    meta = json.loads(_recv_exact(conn, nj))
                    colour = cv2.imdecode(np.frombuffer(_recv_exact(conn, nc), np.uint8), cv2.IMREAD_COLOR)
                    depth = cv2.imdecode(np.frombuffer(_recv_exact(conn, nd), np.uint8), cv2.IMREAD_UNCHANGED)
                    if colour is None or depth is None:
                        self.get_logger().warn("a camera frame did not decode; skipped")
                        continue
                    self._publish(meta, colour, depth)
            except (ConnectionError, OSError, ValueError) as e:
                self.get_logger().info(f"simulator camera gone ({e})")
                conn.close()

    def _info(self, meta, stamp):
        ci = CameraInfo()
        ci.header.stamp, ci.header.frame_id = stamp, self.frame
        ci.width, ci.height = int(meta["w"]), int(meta["h"])
        fx, fy, cx, cy = meta["fx"], meta["fy"], meta["cx"], meta["cy"]
        ci.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        ci.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        ci.d, ci.distortion_model = [0.0] * 5, "plumb_bob"
        return ci

    def _publish(self, meta, colour, depth):
        stamp = Time(seconds=T0 + float(meta["t"])).to_msg()
        for img, enc, pub, step in ((colour, "bgr8", self.pub_rgb, 3), (depth, "16UC1", self.pub_depth, 2)):
            m = Image()
            m.header.stamp, m.header.frame_id = stamp, self.frame
            m.height, m.width = img.shape[:2]
            m.encoding, m.is_bigendian, m.step = enc, 0, img.shape[1] * step
            m.data = img.tobytes()
            pub.publish(m)
        info = self._info(meta, stamp)
        self.pub_rgb_info.publish(info)
        self.pub_depth_info.publish(info)
        self.frames += 1
        if self.frames % 50 == 1:
            self.get_logger().info(f"camera frame {self.frames} at sim {meta['t']:.1f} s")


def main():
    rclpy.init()
    node = SimCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
