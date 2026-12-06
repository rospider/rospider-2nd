"""ROS 2 node: stands in for the vendor stack of a robot that stands still.

It publishes the streams the real robot has at boot (docs/design/sensors.md), with the same
message types, so that the rest of the stack can be started and checked with no hardware and
no simulator. It models no physics: the body does not move.

  outputs  imu (sensor_msgs/Imu in `imu_frame`, orientation of that frame for a body tilted by
           roll_deg / pitch_deg, with noise), joint_states (every movable joint of the URDF; the
           last commanded position, as the vendor driver reports), battery (std_msgs/UInt16 mV),
           scan (sensor_msgs/LaserScan of a round room), depth + camera_info (a plane at
           depth_m, 16UC1 millimetres)
  input    joint_targets (sensor_msgs/JointState [rad]): becomes the reported joint position

Parameters (config/fake_robot.yaml): urdf, *_hz, frames, imu mount yaw, noise, tilt, room radius,
lidar beams and crop, depth size / field of view / distance.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, LaserScan
from std_msgs.msg import UInt16


def _rot(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _quat(R: np.ndarray):
    w = math.sqrt(max(0.0, 1 + np.trace(R))) / 2
    if w < 1e-6:
        raise ValueError("half-turn orientations are not needed here")
    return (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w


class FakeRobot(Node):
    def __init__(self):
        super().__init__("fake_robot")
        p = self.declare_parameter
        for name, default in (("urdf", ""), ("imu_hz", 50.0), ("joint_hz", 20.0), ("battery_hz", 1.0),
                              ("scan_hz", 10.0), ("depth_hz", 15.0), ("imu_frame", "imu_link"),
                              ("imu_mount_yaw_deg", -90.0), ("gyro_noise", 0.002), ("accel_noise", 0.03),
                              ("gyro_bias", [0.0, 0.0, 0.0]), ("roll_deg", 0.0), ("pitch_deg", 0.0),
                              ("battery_mv", 11500), ("scan_frame", "lidar_frame"), ("scan_beams", 450),
                              ("scan_crop_deg", [120.0, 240.0]), ("room_radius", 2.0), ("range_noise", 0.01),
                              ("depth_frame", "depth_cam_frame"), ("depth_width", 640), ("depth_height", 400),
                              ("depth_hfov_deg", 71.0), ("depth_vfov_deg", 48.0), ("depth_m", 0.4),
                              ("depth_scene", "plane")):
            p(name, default)
        g = self.g = lambda n: self.get_parameter(n).value  # noqa: E731
        if not g("urdf"):
            raise RuntimeError("parameter urdf is required")
        self.names = [j.get("name") for j in ET.parse(g("urdf")).getroot().findall("joint")
                      if j.get("type") in ("revolute", "continuous", "prismatic") and j.find("mimic") is None]
        self.q = dict.fromkeys(self.names, 0.0)
        self.rng = np.random.default_rng(0)
        self.depth_bytes = None
        self.pub_imu = self.create_publisher(Imu, "imu", 1)
        self.pub_joint = self.create_publisher(JointState, "joint_states", 1)
        self.pub_batt = self.create_publisher(UInt16, "battery", 1)
        self.pub_scan = self.create_publisher(LaserScan, "scan", 10)
        self.pub_depth = self.create_publisher(Image, "depth", 2)
        self.pub_info = self.create_publisher(CameraInfo, "camera_info", 2)
        # depth_scene "room" (12/06, a preview of the control page): floor, a wall and a box instead of the
        # plane at depth_m, and a matching colour picture on `rgb`
        self.pub_rgb = self.create_publisher(Image, "rgb", 2) if self.g("depth_scene") == "room" else None
        self.rgb_bytes = None
        self.create_subscription(JointState, "joint_targets", self._targets, 10)
        for hz, fn in ((g("imu_hz"), self._imu), (g("joint_hz"), self._joints), (g("battery_hz"), self._battery),
                       (g("scan_hz"), self._scan), (g("depth_hz"), self._depth)):
            if hz > 0:
                self.create_timer(1.0 / hz, fn)

    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _targets(self, m: JointState):
        self.q.update({n: v for n, v in zip(m.name, m.position) if n in self.q})

    def _imu(self):
        g = self.g
        R_base_imu = _rot(2, math.radians(g("imu_mount_yaw_deg")))
        R_world_base = _rot(1, math.radians(g("pitch_deg"))) @ _rot(0, math.radians(g("roll_deg")))
        R_world_imu = R_world_base @ R_base_imu
        m = Imu()
        m.header.stamp, m.header.frame_id = self._stamp(), g("imu_frame")
        m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = _quat(R_world_imu)
        gyro = np.asarray(g("gyro_bias")) + self.rng.normal(0, g("gyro_noise"), 3)
        accel = R_world_imu.T @ np.array([0, 0, 9.80665]) + self.rng.normal(0, g("accel_noise"), 3)
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, gyro)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, accel)
        self.pub_imu.publish(m)

    def _joints(self):
        m = JointState()
        m.header.stamp = self._stamp()
        m.name, m.position = list(self.names), [float(self.q[n]) for n in self.names]
        self.pub_joint.publish(m)

    def _battery(self):
        self.pub_batt.publish(UInt16(data=int(self.g("battery_mv"))))

    def _scan(self):
        g = self.g
        n, hz = int(g("scan_beams")), g("scan_hz")
        m = LaserScan()
        m.header.stamp, m.header.frame_id = self._stamp(), g("scan_frame")
        m.angle_min, m.angle_increment = 0.0, 2 * math.pi / n
        m.angle_max = m.angle_increment * (n - 1)
        m.scan_time, m.time_increment = 1.0 / hz, 1.0 / hz / n
        m.range_min, m.range_max = 0.02, 12.0
        r = g("room_radius") + self.rng.normal(0, g("range_noise"), n)
        a = np.degrees(np.arange(n) * m.angle_increment)
        lo, hi = g("scan_crop_deg")
        r[(a >= lo) & (a <= hi)] = np.nan          # the vendor driver crops the sector behind the lidar
        m.ranges = r.astype(np.float32).tolist()
        self.pub_scan.publish(m)

    def _depth(self):
        g = self.g
        w, h = int(g("depth_width")), int(g("depth_height"))
        stamp = self._stamp()
        img = Image()
        img.header.stamp, img.header.frame_id = stamp, g("depth_frame")
        img.width, img.height, img.encoding, img.step = w, h, "16UC1", 2 * w
        if self.depth_bytes is None:
            if g("depth_scene") == "room":
                d, rgb = _room(w, h, g("depth_hfov_deg"), g("depth_vfov_deg"))
                self.depth_bytes, self.rgb_bytes = (d * 1000).astype(np.uint16).tobytes(), rgb.tobytes()
            else:
                self.depth_bytes = np.full((h, w), int(g("depth_m") * 1000), dtype=np.uint16).tobytes()
        img.data = self.depth_bytes
        info = CameraInfo()
        info.header = img.header
        info.width, info.height = w, h
        fx = w / 2 / math.tan(math.radians(g("depth_hfov_deg")) / 2)
        fy = h / 2 / math.tan(math.radians(g("depth_vfov_deg")) / 2)
        info.k = [fx, 0.0, w / 2, 0.0, fy, h / 2, 0.0, 0.0, 1.0]
        info.distortion_model = "plumb_bob"
        self.pub_depth.publish(img)
        self.pub_info.publish(info)
        if self.pub_rgb is not None:
            c = Image()
            c.header = img.header
            c.width, c.height, c.encoding, c.step = w, h, "bgr8", 3 * w
            c.data = self.rgb_bytes
            self.pub_rgb.publish(c)


def _room(w: int, h: int, hfov_deg: float, vfov_deg: float):
    """A camera 0.36 m above the floor looking level: floor below, a wall 2.4 m ahead, a box 0.8 m ahead
    and a little right, a gap without readings top-left. -> (depth [m], BGR picture)."""
    u = (np.arange(w) - w / 2) / (w / 2) * math.tan(math.radians(hfov_deg) / 2)
    v = (np.arange(h) - h / 2) / (h / 2) * math.tan(math.radians(vfov_deg) / 2)
    U, V = np.meshgrid(u, v)
    d = np.full((h, w), 2.4, np.float32)
    floor = V > 1e-3
    d = np.where(floor, np.minimum(d, 0.36 / np.maximum(V, 1e-3)), d)
    box = (U > 0.05) & (U < 0.35) & (V > -0.15) & (d > 0.8)
    d = np.where(box, 0.8, d).astype(np.float32)
    d[: h // 6, : w // 5] = 0.0
    shade = np.clip(255 - 70 * d, 60, 230).astype(np.uint8)
    rgb = np.stack([shade * 0.9, shade * 0.85, shade * 0.8], -1).astype(np.uint8)
    rgb[floor & ~box] = (np.stack([shade * 0.55, shade * 0.6, shade * 0.62], -1)[floor & ~box]).astype(np.uint8)
    rgb[box] = (40, 110, 200)
    return d, rgb


def main():
    rclpy.init()
    node = FakeRobot()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
