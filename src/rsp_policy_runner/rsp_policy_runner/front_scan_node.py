"""ROS 2 node: depth camera -> /rsp/front_scan for v3V policies (perception.FrontScan).

  inputs   depth image (sensor_msgs/Image, 16UC1 millimetres or 32FC1 metres), its CameraInfo,
           /imu (roll / pitch to level the points, as the training rays are yaw-aligned),
           TF base_link <- the image's optical frame (the official stack publishes the arm
           and camera frames from its joint states)
  output   /rsp/front_scan (std_msgs/Float32MultiArray, cells in policy.json order),
           /rsp/front_scan_unseen (std_msgs/Float32, share of cells with no depth point)

The grid (cell centres, resolution, offset) comes from the policy's policy.json, so the map
matches the grid the policy was trained with (RSP_SCAN_X0 at export). Reads only; it never
commands the arm. Whether the camera can see the grid depends on the arm pose:
tools/camera_coverage.py and docs/design/deployment.md.

Parameters: policy_dir, depth_topic (/depth_cam/depth/image_raw), info_topic
(/depth_cam/depth/camera_info), base_frame (base_link), stride (4), hold_s (0.5).
"""
from __future__ import annotations

import json
import math
import pathlib
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Float32, Float32MultiArray

from .perception import FrontScan, depth_to_points


def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def image_to_metres(m: Image) -> np.ndarray:
    if m.encoding in ("16UC1", "mono16"):
        d = np.frombuffer(bytes(m.data), dtype=np.uint16).reshape(m.height, m.step // 2)[:, :m.width]
        return d.astype(np.float32) / 1000.0
    if m.encoding == "32FC1":
        return np.frombuffer(bytes(m.data), dtype=np.float32).reshape(m.height, m.step // 4)[:, :m.width]
    raise ValueError(f"depth encoding {m.encoding} not handled")


class FrontScanNode(Node):
    def __init__(self):
        super().__init__("rsp_front_scan")
        p = self.declare_parameter
        p("policy_dir", "")
        p("depth_topic", "/depth_cam/depth/image_raw")
        p("info_topic", "/depth_cam/depth/camera_info")
        p("base_frame", "base_link")
        p("stride", 4)
        p("hold_s", 0.5)
        d = json.loads((pathlib.Path(self.get_parameter("policy_dir").value) / "policy.json").read_text())
        if "front_scan" not in d:
            raise RuntimeError("this policy has no front_scan term (not a v3V policy)")
        fs = d["front_scan"]
        self.scan = FrontScan(np.array(fs["ray_starts_base_xy"]), float(fs["res"]), float(fs["offset"]),
                              hold_s=float(self.get_parameter("hold_s").value))
        import tf2_ros
        self.tf_buf = tf2_ros.Buffer()
        self.tf = tf2_ros.TransformListener(self.tf_buf, self)
        self.K = None
        self.roll = self.pitch = 0.0
        self.create_subscription(CameraInfo, self.get_parameter("info_topic").value, self._info, 1)
        self.create_subscription(Imu, "/imu", self._imu, 10)
        self.create_subscription(Image, self.get_parameter("depth_topic").value, self._depth, 2)
        self.pub = self.create_publisher(Float32MultiArray, "/rsp/front_scan", 10)
        self.pub_unseen = self.create_publisher(Float32, "/rsp/front_scan_unseen", 10)
        self.get_logger().info(f"front scan: {len(self.scan.xy)} cells, x {self.scan.xy[:, 0].min():.2f}.."
                               f"{self.scan.xy[:, 0].max():.2f} m")

    def _info(self, m: CameraInfo):
        self.K = (m.k[0], m.k[4], m.k[2], m.k[5])

    def _imu(self, m: Imu):
        q = m.orientation
        r = quat_to_matrix(q.x, q.y, q.z, q.w)
        self.roll = math.atan2(r[2, 1], r[2, 2])
        self.pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))

    def _depth(self, m: Image):
        if self.K is None:
            return
        try:
            tr = self.tf_buf.lookup_transform(self.get_parameter("base_frame").value, m.header.frame_id,
                                              rclpy.time.Time())
        except Exception as e:  # noqa: BLE001  (tf2 raises several types)
            self.get_logger().warn(f"no TF {m.header.frame_id} -> base: {e}", throttle_duration_sec=5.0)
            return
        t, q = tr.transform.translation, tr.transform.rotation
        R = quat_to_matrix(q.x, q.y, q.z, q.w)
        pts = depth_to_points(image_to_metres(m), *self.K, stride=int(self.get_parameter("stride").value))
        pts_base = pts @ R.T + np.array([t.x, t.y, t.z])
        v = self.scan.update(pts_base, self.roll, self.pitch, time.monotonic())
        self.pub.publish(Float32MultiArray(data=[float(x) for x in v]))
        self.pub_unseen.publish(Float32(data=self.scan.unseen))


def main():
    rclpy.init()
    node = FrontScanNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
