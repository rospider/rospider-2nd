"""ROS 2 node: leg odometry for robot_localization (core.py has the method and the reasons).

  inputs   joint_states (sensor_msgs/JointState, servo read-back), imu (sensor_msgs/Imu:
           orientation for roll and pitch, angular velocity), gait_phase (std_msgs/Float32
           from rsp_policy_runner), cmd_vel (only for the fallback)
  outputs  leg_odom (nav_msgs/Odometry, twist only, child frame base_footprint: velocity in
           the gravity-levelled body frame; pose is not filled)
           TF base_footprint -> base_link (roll, pitch and the body height above the stance feet)

The node reads sensors and publishes estimates. It does not command anything.

Timing: the odometry runs `lag` seconds behind the clock, at a time for which every joint has a
sample on both sides, and the IMU and the gait phase are taken at that same time. Joint read
times: /joint_states carries one stamp for all joints. When the servo driver (rsp_hw, not
written yet) reads the servos in turn it has to give a time per joint; until then the message
stamp is used for all of them, which is right only if all 18 are read in one cycle.

Fallback (`fallback: true`): while a motion is commanded and no measurement has come for
`fallback_after` s, publishes command x `cmd_ratio` with the large `fallback_sigma`.

Parameters: urdf (path), rate_hz [18.2], lag [0.08], segment_s [0.16], sigma_floor [0.02],
fallback, fallback_after [1.0],
fallback_sigma [0.08], cmd_ratio [0.97, 0.68, 0.94],
publish_tf [true; false when another node
owns base_footprint -> base_link, as the vendor URDF does], odom_frame, footprint_frame, base_frame.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32
from tf2_ros import TransformBroadcaster

from .core import JointTrack, LegOdometry
from .kinematics import LEGS, PARTS, LegKinematics

NAMES = [f"{p}_{leg}_joint" for leg in LEGS for p in PARTS]


def quat_rotate_inverse(q_xyzw, v):
    x, y, z, w = q_xyzw
    qv = np.array([x, y, z])
    t = 2.0 * np.cross(qv, v)
    return v - w * t + np.cross(qv, t)


class _Buffer:
    """Stamped samples; value at a past time by linear interpolation (phase: on the circle)."""

    def __init__(self, circular: bool = False, keep: int = 64):
        self.d = deque(maxlen=keep)
        self.circular = circular

    def push(self, t: float, v) -> None:
        self.d.append((t, np.asarray(v, dtype=float)))

    def at(self, t: float):
        if not self.d:
            return None
        prev = self.d[0]
        for cur in self.d:
            if cur[0] >= t:
                if cur[0] == prev[0]:
                    return cur[1]
                a = min(max((t - prev[0]) / (cur[0] - prev[0]), 0.0), 1.0)
                dv = cur[1] - prev[1]
                if self.circular:
                    dv = np.remainder(dv + math.pi, 2 * math.pi) - math.pi
                return prev[1] + a * dv
            prev = cur
        return self.d[-1][1]


class LegOdomNode(Node):
    def __init__(self):
        super().__init__("rsp_leg_odom")
        p = self.declare_parameter
        p("urdf", "")
        p("rate_hz", 18.2)
        p("lag", 0.08)
        p("segment_s", 0.16)
        p("sigma_floor", 0.02)
        p("publish_tf", True)
        p("odom_frame", "odom")
        p("footprint_frame", "base_footprint")
        p("base_frame", "base_link")
        p("fallback", True)
        p("fallback_after", 1.0)
        p("fallback_sigma", 0.08)
        p("cmd_ratio", [0.97, 0.68, 0.94])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if not g("urdf"):
            raise RuntimeError("parameter urdf is required (src/rsp_description/urdf/rospider_walk.urdf)")
        self.kin = LegKinematics(g("urdf"))
        self.odo = LegOdometry(self.kin, segment_s=float(g("segment_s")), sigma_floor=float(g("sigma_floor")))
        self.track = JointTrack(18)
        self.grav, self.gyro, self.phase = _Buffer(), _Buffer(), _Buffer(circular=True)
        self.cmd = np.zeros(3)
        self.t_meas = None
        self.create_subscription(JointState, "joint_states", self._joints, 20)
        self.create_subscription(Imu, "imu", self._imu, 50)
        self.create_subscription(Float32, "gait_phase", self._phase, 20)
        self.create_subscription(Twist, "cmd_vel", self._cmd, 10)
        self.pub = self.create_publisher(Odometry, "leg_odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / float(g("rate_hz")), self._tick)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _stamp(self, m) -> float:
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        return t if t > 0 else self._now()

    def _joints(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        have = [k for k, n in enumerate(NAMES) if n in idx]
        self.track.push(np.array(have, dtype=int), [m.position[idx[NAMES[k]]] for k in have], self._stamp(m))

    def _imu(self, m: Imu):
        t, q = self._stamp(m), m.orientation
        self.grav.push(t, quat_rotate_inverse((q.x, q.y, q.z, q.w), np.array([0.0, 0.0, -1.0])))
        self.gyro.push(t, np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z]))

    def _phase(self, m: Float32):
        self.phase.push(self._now(), [m.data])

    def _cmd(self, m: Twist):
        self.cmd = np.array([m.linear.x, m.linear.y, m.angular.z])

    def _tick(self):
        t = self._now() - float(self.get_parameter("lag").value)
        q, ok = self.track.at(t)
        gb, gyro, ph = self.grav.at(t), self.gyro.at(t), self.phase.at(t)
        if gb is None or gyro is None:
            return
        # without a runner the gait clock is unknown: a constant phase makes all six feet count
        phase = float(ph[0]) if ph is not None else 0.0
        roll, pitch = math.atan2(-gb[1], -gb[2]), math.atan2(gb[0], math.hypot(gb[1], gb[2]))
        m = self.odo.update(t, q, ok, roll, pitch, gyro, phase)
        if ok.all():
            if self.get_parameter("publish_tf").value:
                self._send_tf(t, q, roll, pitch)
        if m is not None:
            self.t_meas = t
            self._send(m.stamp, m.v, m.cov)
        elif (self.get_parameter("fallback").value and np.abs(self.cmd).max() > 0.03
              and (self.t_meas is None or t - self.t_meas > float(self.get_parameter("fallback_after").value))):
            r = np.asarray(self.get_parameter("cmd_ratio").value, dtype=float)
            s = float(self.get_parameter("fallback_sigma").value) ** 2
            self._send(t, np.array([self.cmd[0] * r[0], self.cmd[1] * r[1], 0.0]), np.array([s, s, s]))

    def _send(self, t: float, v: np.ndarray, var: np.ndarray):
        o = Odometry()
        o.header.stamp = Time(nanoseconds=int(t * 1e9)).to_msg()
        o.header.frame_id, o.child_frame_id = self.get_parameter("odom_frame").value, self.get_parameter("footprint_frame").value
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = (float(x) for x in v)
        cov = np.full(6, 1e3)                 # angular velocity is not measured here
        cov[:3] = var
        o.twist.covariance = [float(x) for x in np.diag(cov).reshape(-1)]
        o.pose.covariance = [float(x) for x in (np.eye(6) * 1e6).reshape(-1)]
        self.pub.publish(o)

    def _send_tf(self, t: float, q: np.ndarray, roll: float, pitch: float):
        from .core import rot_level
        r = rot_level(roll, pitch)
        z = np.sort([(r @ self.kin.foot(leg, q[3 * i:3 * i + 3]))[2] for i, leg in enumerate(LEGS)])
        tr = TransformStamped()
        tr.header.stamp = Time(nanoseconds=int(t * 1e9)).to_msg()
        tr.header.frame_id, tr.child_frame_id = self.get_parameter("footprint_frame").value, self.get_parameter("base_frame").value
        tr.transform.translation.z = float(-np.median(z[:3]))
        cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        tr.transform.rotation.x, tr.transform.rotation.y = sr * cp, cr * sp
        tr.transform.rotation.z, tr.transform.rotation.w = -sr * sp, cr * cp
        self.tf.sendTransform(tr)


def main():
    rclpy.init()
    node = LegOdomNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
