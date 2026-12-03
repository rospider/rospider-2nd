"""ROS 2 node: levels the 2D lidar scan with the IMU (core.py has the method and its limits).

  inputs   scan_in (sensor_msgs/LaserScan from the lidar driver)
           imu (sensor_msgs/Imu, orientation: roll and pitch)
           TF base_link -> <scan frame> once (robot_state_publisher), and, with
           height_from_tf, TF base_footprint -> base_link (rsp_odom) for the body height
  outputs  scan (LaserScan in frame `lidar_level`: at the lidar, levelled, heading
           of the body; beams that hit the floor are +inf)
           TF base_footprint -> lidar_level
           scan_dropped (std_msgs/Float32): share of valid beams dropped as floor

The node reads sensors and publishes; it commands nothing.

Time: beam i was taken at scan start + i x time_increment. Some drivers stamp a scan with the
time of its last beam: set stamp_is_end and the header is moved back by the scan duration. Roll
and pitch are interpolated from the IMU at each beam's time. A scan is held back until the IMU
has a sample newer than its last beam (at most `wait` s, then it goes out with the latest).
With deskew_yaw [true] every beam is also turned by how much the body's heading (IMU yaw) differs
between that beam's time and the time of the LAST beam, and the output scan is stamped with the
time of the last beam and time_increment 0: one instant, which is what slam_toolbox assumes.

Parameters: stamp_is_end [false], beams_reversed [false: beam 0 was taken first; true for a
driver that reverses the order of a clockwise lidar, as ldlidar_stl_ros2 does with
laser_scan_dir], body_height [0.085 m: base_link above the
floor while standing; measure on the robot], height_from_tf [false], floor_clear [0.04 m],
ceiling [0 = off], wait [0.05],
base_frame, footprint_frame, level_frame.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, Float32
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from .core import level_scan


def quat_R(x, y, z, w) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class ScanLevelNode(Node):
    def __init__(self):
        super().__init__("rsp_scan_level")
        p = self.declare_parameter
        p("stamp_is_end", False)
        p("beams_reversed", False)
        p("body_height", 0.085)
        p("height_from_tf", False)
        p("floor_clear", 0.04)
        p("ceiling", 0.0)
        p("wait", 0.05)
        p("deskew_yaw", True)
        p("base_frame", "base_link")
        p("footprint_frame", "base_footprint")
        p("level_frame", "lidar_level")
        self.g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.att = deque(maxlen=200)          # (t, roll, pitch)
        self.pending = deque(maxlen=4)
        self.mount = None
        self.tf_buf = Buffer()
        self.tf_listen = TransformListener(self.tf_buf, self)
        self.tf_out = TransformBroadcaster(self)
        self.create_subscription(Imu, "imu", self._imu, 100)
        self.create_subscription(LaserScan, "scan_in", self._scan, 10)
        self.pub = self.create_publisher(LaserScan, "scan", 10)
        self.hold = False                    # scan_hold (std_msgs/Bool) true: no scan goes out (on stairs, nav-plan N5)
        self.create_subscription(Bool, "scan_hold", lambda m: setattr(self, "hold", bool(m.data)), 10)
        self.pub_drop = self.create_publisher(Float32, "scan_dropped", 10)
        self.create_timer(0.01, self._flush)

    def _imu(self, m: Imu):
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        q = m.orientation
        gb = quat_R(q.x, q.y, q.z, q.w).T @ np.array([0.0, 0.0, -1.0])   # gravity in the body
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.att:                                  # unwrapped, so that it can be interpolated
            yaw += 2 * math.pi * round((self.att[-1][3] - yaw) / (2 * math.pi))
        self.att.append((t, math.atan2(-gb[1], -gb[2]), math.atan2(gb[0], math.hypot(gb[1], gb[2])), yaw))

    def _scan(self, m: LaserScan):
        if self.hold:
            return
        self.pending.append((self.get_clock().now().nanoseconds * 1e-9, m))

    def _mount(self, frame: str) -> bool:
        if self.mount is None:
            try:
                tf = self.tf_buf.lookup_transform(self.g("base_frame"), frame, Time()).transform
            except Exception:  # noqa: BLE001  not published yet
                return False
            r, t = tf.rotation, tf.translation
            self.mount = (quat_R(r.x, r.y, r.z, r.w), np.array([t.x, t.y, t.z]))
        return True

    def _flush(self):
        while self.pending:
            arrived, m = self.pending[0]
            n = len(m.ranges)
            dur = m.time_increment * max(n - 1, 0)
            t0 = Time.from_msg(m.header.stamp).nanoseconds * 1e-9 - (dur if self.g("stamp_is_end") else 0.0)
            now = self.get_clock().now().nanoseconds * 1e-9
            late = now - arrived > float(self.g("wait"))
            if not self.att or not self._mount(m.header.frame_id):
                if late:
                    self.pending.popleft()          # no attitude or no mount: nothing honest to publish
                    self.get_logger().warn("scan dropped: no IMU or no TF base_link -> scan frame",
                                           throttle_duration_sec=5.0)
                    continue
                return
            if self.att[-1][0] < t0 + dur and not late:
                return
            self.pending.popleft()
            a = np.array(self.att)
            order = np.arange(n)[::-1] if self.g("beams_reversed") else np.arange(n)
            tb = t0 + m.time_increment * order
            roll, pitch = np.interp(tb, a[:, 0], a[:, 1]), np.interp(tb, a[:, 0], a[:, 2])
            deskew = bool(self.g("deskew_yaw")) and dur > 0.0
            t_ref = t0 + dur if deskew else t0
            yaw = np.interp(tb, a[:, 0], a[:, 3]) - np.interp(t_ref, a[:, 0], a[:, 3]) if deskew else None
            h = float(self.g("body_height"))
            if self.g("height_from_tf"):
                try:
                    h = self.tf_buf.lookup_transform(self.g("footprint_frame"), self.g("base_frame"), Time()).transform.translation.z
                except Exception:  # noqa: BLE001
                    pass
            ceil = float(self.g("ceiling"))
            out = level_scan(m.ranges, m.angle_min, m.angle_increment, roll, pitch, *self.mount, h,
                             floor_clear=float(self.g("floor_clear")), ceiling=ceil if ceil > 0 else None,
                             range_min=m.range_min, range_max=m.range_max, yaw=yaw)
            s = LaserScan()
            s.header.stamp = Time(nanoseconds=int(t_ref * 1e9)).to_msg()
            s.header.frame_id = self.g("level_frame")
            s.angle_min, s.angle_max, s.angle_increment = m.angle_min, m.angle_max, m.angle_increment
            s.time_increment, s.scan_time, s.range_min, s.range_max = (0.0 if deskew else m.time_increment), m.scan_time, m.range_min, m.range_max
            s.ranges = out.ranges.astype(np.float32).tolist()
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = s.header.stamp, self.g("footprint_frame"), self.g("level_frame")
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (float(v) for v in out.origin)
            tf.transform.rotation.w = 1.0
            self.tf_out.sendTransform(tf)
            self.pub.publish(s)
            self.pub_drop.publish(Float32(data=out.n_floor / max(out.n_in, 1)))


def main():
    rclpy.init()
    node = ScanLevelNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
