"""ROS 2 node: IMU of any driver -> sensor_msgs/Imu in the base frame, calibrated.

  input    imu_in (sensor_msgs/Imu, any frame that TF connects to `base_frame`)
  output   imu (sensor_msgs/Imu, frame `base_frame`)

What it does, in order: gyro and accelerometer calibration (parameters, identity by default),
rotation into the base frame (TF base_frame <- frame of the message, looked up once: the mount is
rigid), covariances from the parameters. An input without orientation (all zero, or covariance
[0] = -1) stays without one: orientation_covariance[0] = -1, as sensor_msgs/Imu defines.

Parameters: base_frame, gyro_bias [3], accel_matrix [9, row-major], accel_bias [3],
gyro_stddev [rad/s], accel_stddev [m/s^2], orientation_stddev [rad] (0 = keep the input's
covariance, rotated). Calibration values are written by `ros2 run rsp_sensors imu_static_calib`.
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu
from tf2_ros import Buffer, TransformListener

from .core import ImuCalib, R_to_quat, imu_to_base, quat_to_R


def _cov(R: np.ndarray, cov_in, stddev: float) -> list[float]:
    c = np.eye(3) * stddev ** 2 if stddev > 0 else R @ np.asarray(cov_in, float).reshape(3, 3) @ R.T
    return c.reshape(-1).tolist()


class ImuAdapter(Node):
    def __init__(self):
        super().__init__("imu_adapter")
        p = self.declare_parameter
        p("base_frame", "base_link")
        p("gyro_bias", [0.0, 0.0, 0.0])
        p("accel_matrix", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        p("accel_bias", [0.0, 0.0, 0.0])
        p("gyro_stddev", 0.0)
        p("accel_stddev", 0.0)
        p("orientation_stddev", 0.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base = g("base_frame")
        self.calib = ImuCalib.from_values(g("gyro_bias"), g("accel_matrix"), g("accel_bias"))
        self.std = {k: float(g(k + "_stddev")) for k in ("gyro", "accel", "orientation")}
        self.R = None                       # base <- imu, from TF
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        # reliable: a reliable publisher serves reliable and best-effort subscribers alike
        self.pub = self.create_publisher(Imu, "imu", 10)
        self.create_subscription(Imu, "imu_in", self._imu, qos_profile_sensor_data)

    def _mount(self, frame: str) -> bool:
        if self.R is None:
            if not self.tf.can_transform(self.base, frame, Time()):
                self.get_logger().warn(f"waiting for TF {self.base} <- {frame}", throttle_duration_sec=5.0)
                return False
            q = self.tf.lookup_transform(self.base, frame, Time()).transform.rotation
            self.R = quat_to_R(q.x, q.y, q.z, q.w)
            self.get_logger().info(f"IMU mount {self.base} <- {frame}:\n{np.round(self.R, 4)}")
        return True

    def _imu(self, m: Imu):
        if not self._mount(m.header.frame_id):
            return
        gyro, accel = self.calib.apply([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z],
                                       [m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
        q = m.orientation
        has_q = m.orientation_covariance[0] >= 0 and (q.x, q.y, q.z, q.w) != (0.0, 0.0, 0.0, 0.0)
        gyro, accel, Rwb = imu_to_base(self.R, gyro, accel, quat_to_R(q.x, q.y, q.z, q.w) if has_q else None)
        out = Imu()
        out.header.stamp, out.header.frame_id = m.header.stamp, self.base
        out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z = map(float, gyro)
        out.linear_acceleration.x, out.linear_acceleration.y, out.linear_acceleration.z = map(float, accel)
        out.angular_velocity_covariance = _cov(self.R, m.angular_velocity_covariance, self.std["gyro"])
        out.linear_acceleration_covariance = _cov(self.R, m.linear_acceleration_covariance, self.std["accel"])
        if has_q:
            o = out.orientation
            o.x, o.y, o.z, o.w = R_to_quat(Rwb)
            out.orientation_covariance = _cov(self.R, m.orientation_covariance, self.std["orientation"])
        else:
            out.orientation_covariance[0] = -1.0
        self.pub.publish(out)


def main():
    rclpy.init()
    node = ImuAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
