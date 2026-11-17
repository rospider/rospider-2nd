"""Read-only checks of a robot that stands still: IMU, lidar, depth camera.

Each tool listens for `duration` s, writes a YAML report to `output` and exits. Nothing is
commanded. The robot has to rest on a level floor with the scene at rest.

  ros2 run rsp_sensors imu_static_calib --ros-args -r imu_in:=/ros_robot_controller/imu_raw \
      -p output:=imu.yaml -p params_output:=imu_calib.yaml
      gyro bias and noise, accelerometer noise and scale, where gravity points. params_output is
      a parameter file for imu_adapter (gyro_bias, gyro_stddev, accel_stddev). With TF present,
      `up_in_base` shows whether the mount rotation in the URDF puts gravity on base z.
  ros2 run rsp_sensors scan_check --ros-args -r scan:=/scan_raw -p output:=scan.yaml
      rate, angles, share of valid beams, range noise per beam.
  ros2 run rsp_sensors depth_check --ros-args -r depth:=/depth_cam/depth/image_raw \
      -r camera_info:=/depth_cam/depth/camera_info -p output:=depth.yaml
      resolution, field of view from CameraInfo, valid share, nearest reading, noise.

Parameters: duration [s], output, and per tool: gravity [m/s^2] and base_frame (imu);
depth_unit [m per count of an integer image; 0.001 for 16UC1 in millimetres] (depth).
"""
from __future__ import annotations

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from tf2_ros import Buffer, TransformListener

from . import core


def _plain(v):
    """numpy scalars and arrays -> built-in types, so that YAML can write them."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


class Collector(Node):
    """Collects for `duration` s after the first message, then calls finish() once and stops."""

    def __init__(self, name: str):
        super().__init__(name)
        self.declare_parameter("duration", 20.0)
        self.declare_parameter("output", name + ".yaml")
        self.rate = core.RateStats(window=100000)
        self.t_first = None
        self.create_timer(0.2, self._check)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def seen(self, header):
        t = self.now()
        self.t_first = self.t_first or t
        ns = Time.from_msg(header.stamp).nanoseconds
        self.rate.add(t, ns * 1e-9 if ns else None)

    def _check(self):
        if self.t_first is None:
            self.get_logger().info("waiting for the first message", throttle_duration_sec=5.0)
        elif self.now() - self.t_first >= self.get_parameter("duration").value:
            report = {"stream": self.rate.summary(self.now()), **self.finish()}
            self.write(self.get_parameter("output").value, report)
            raise SystemExit

    def write(self, path: str, data: dict):
        with open(path, "w") as f:
            yaml.safe_dump(_plain(data), f, sort_keys=False)
        self.get_logger().info(f"written: {path}")

    def finish(self) -> dict:
        raise NotImplementedError


class ImuStatic(Collector):
    def __init__(self):
        super().__init__("imu_static_calib")
        self.declare_parameter("gravity", 9.80665)
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("params_output", "")
        self.gyro, self.accel, self.frame = [], [], ""
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.create_subscription(Imu, "imu_in", self._on, qos_profile_sensor_data)

    def _on(self, m: Imu):
        self.seen(m.header)
        self.frame = m.header.frame_id
        self.gyro.append([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        self.accel.append([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])

    def finish(self) -> dict:
        r = core.imu_static_calibration(np.array(self.gyro), np.array(self.accel), self.get_parameter("gravity").value)
        r["frame_id"] = self.frame
        base = self.get_parameter("base_frame").value
        if self.tf.can_transform(base, self.frame, Time()):
            q = self.tf.lookup_transform(base, self.frame, Time()).transform.rotation
            up = core.quat_to_R(q.x, q.y, q.z, q.w) @ np.array(r["up_in_sensor"])
            r["up_in_base"] = up.tolist()      # (0, 0, 1) on a level floor if the URDF mount is right
            r["tilt_in_base_deg"] = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
        else:
            r["up_in_base"] = None             # no TF: start robot_state_publisher to get this check
        out = self.get_parameter("params_output").value
        if out:
            self.write(out, {"imu_adapter": {"ros__parameters": {
                "gyro_bias": r["gyro_bias"], "gyro_stddev": float(np.mean(r["gyro_std"])),
                "accel_stddev": float(np.mean(r["accel_std"]))}}})
        return {"imu": r}


class ScanCheck(Collector):
    def __init__(self):
        super().__init__("scan_check")
        self.ranges, self.meta = [], {}
        self.create_subscription(LaserScan, "scan", self._on, qos_profile_sensor_data)

    def _on(self, m: LaserScan):
        self.seen(m.header)
        self.meta = {"frame_id": m.header.frame_id, "angle_min": m.angle_min, "angle_max": m.angle_max,
                     "angle_increment": m.angle_increment, "time_increment": m.time_increment,
                     "scan_time": m.scan_time, "range_min": m.range_min, "range_max": m.range_max,
                     "has_intensities": len(m.intensities) > 0}
        if not self.ranges or len(m.ranges) == len(self.ranges[0]):
            self.ranges.append(np.array(m.ranges, dtype=float))

    def finish(self) -> dict:
        s = core.scan_statistics(np.array(self.ranges), self.meta["range_min"], self.meta["range_max"])
        if s["nearest_beam"] is not None:
            s["nearest_angle"] = self.meta["angle_min"] + s["nearest_beam"] * self.meta["angle_increment"]
        return {"scan": {**self.meta, **s}}


class DepthCheck(Collector):
    def __init__(self):
        super().__init__("depth_check")
        self.declare_parameter("depth_unit", 0.001)
        self.frames, self.info, self.meta = [], None, {}
        self.create_subscription(Image, "depth", self._on, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "camera_info", self._info, qos_profile_sensor_data)

    def _info(self, m: CameraInfo):
        self.info = m

    def _on(self, m: Image):
        self.seen(m.header)
        self.meta = {"frame_id": m.header.frame_id, "encoding": m.encoding}
        types = {"16UC1": np.uint16, "mono16": np.uint16, "32FC1": np.float32}
        if m.encoding not in types:
            self.get_logger().error(f"depth encoding {m.encoding} not handled", throttle_duration_sec=5.0)
            return
        a = np.frombuffer(bytes(m.data), dtype=types[m.encoding]).reshape(m.height, m.step // (2 if types[m.encoding] is np.uint16 else 4))[:, :m.width]
        scale = 1.0 if m.encoding == "32FC1" else self.get_parameter("depth_unit").value
        if len(self.frames) < 200:             # 200 frames of 640 x 400 float32 are 200 MB at most
            self.frames.append(a.astype(np.float32) * scale)

    def finish(self) -> dict:
        r = {**self.meta, **(core.depth_statistics(np.array(self.frames)) if self.frames else {})}
        if self.info is not None:
            k = self.info.k
            h, v = core.fov_deg(self.info.width, self.info.height, k[0], k[4])
            r["camera_info"] = {"frame_id": self.info.header.frame_id, "width": self.info.width, "height": self.info.height,
                                "fx": k[0], "fy": k[4], "cx": k[2], "cy": k[5], "hfov_deg": h, "vfov_deg": v,
                                "distortion_model": self.info.distortion_model, "d": list(self.info.d)}
        return {"depth": r}


def _run(cls):
    rclpy.init()
    node = cls()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def imu_main():
    _run(ImuStatic)


def scan_main():
    _run(ScanCheck)


def depth_main():
    _run(DepthCheck)
