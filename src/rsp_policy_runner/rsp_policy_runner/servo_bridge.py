"""ROS 2 node: joint_targets (rad) -> bus-servo pulses.

Default is a dry run: the pulses are published on servo_preview (sensor_msgs/JointState,
position = pulse, name = joint) and nothing reaches the servos. Only with the parameter
`armed` true does it publish the official servo_controller_msgs/ServosPosition on
/servo_controller (pulse unit, duration = one tick), the topic the official stack and the
earlier rospider runner use. Arming is a robot test step (docs/design/deployment.md) and needs
the user's go-ahead; this repository does not move the robot on its own.

Guards (both modes): a target outside the URDF limits x 0.95 is clipped; a jump larger than
one tick of servo travel at top speed (from `rate_hz`, the policy rate) is limited to that step; joints missing
from a message keep their last pulse; nothing is sent until a full first message arrived.
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .core import urdf_joint_limits
from .servo_map import ServoMap


class ServoBridge(Node):
    def __init__(self):
        super().__init__("rsp_servo_bridge")
        self.declare_parameter("armed", False)
        # rate_hz = policy.json policy_rate_hz (the runner's tick). The step limit and the servo
        # move time follow it; 0 for max_pulse_step / duration means "derive from rate_hz".
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("max_pulse_step", 0)
        self.declare_parameter("duration", 0.0)
        self.declare_parameter("servo_map", "")
        self.declare_parameter("urdf", "")
        self.declare_parameter("limit_factor", 0.95)
        if not self.get_parameter("servo_map").value or not self.get_parameter("urdf").value:
            raise RuntimeError("parameters servo_map (rsp_description/config/servos.yaml) and urdf are required")
        self.map = ServoMap.load(self.get_parameter("servo_map").value)
        rate = float(self.get_parameter("rate_hz").value)
        if rate <= 0:
            raise RuntimeError("rate_hz must be the policy rate (policy.json policy_rate_hz)")
        self.step = float(self.get_parameter("max_pulse_step").value) or float(self.map.max_pulse_step(rate))
        self.duration = float(self.get_parameter("duration").value) or 1.0 / rate
        self.names = self.map.names
        self.lo, self.hi = urdf_joint_limits(self.get_parameter("urdf").value, self.names,
                                             float(self.get_parameter("limit_factor").value))
        self.last = None
        self.create_subscription(JointState, "joint_targets", self._on_target, 10)
        self.preview = self.create_publisher(JointState, "servo_preview", 10)
        self.servo_pub = None
        if self.get_parameter("armed").value:
            from servo_controller_msgs.msg import ServosPosition  # official message package
            self.servo_pub = self.create_publisher(ServosPosition, "servo_command", 10)
        self.get_logger().warn(f"servo bridge: armed={self.servo_pub is not None} "
                               f"({'publishing servo_command' if self.servo_pub else 'dry run, servo_preview only'}), "
                               f"{rate:.2f} Hz, step {self.step:.0f} pulses, move time {self.duration:.3f} s")

    def _on_target(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        if self.last is None and not all(n in idx for n in self.names):
            return
        angle = np.array([m.position[idx[n]] if n in idx else np.nan for n in self.names])
        angle = np.clip(angle, self.lo, self.hi)
        pulse = np.array([self.map.rad_to_pulse(n, a) if np.isfinite(a) else -1
                          for n, a in zip(self.names, angle)], dtype=float)
        if self.last is not None:
            keep = pulse < 0
            pulse[keep] = self.last[keep]
            pulse = self.last + np.clip(pulse - self.last, -self.step, self.step)
        pulse = np.round(pulse)
        self.last = pulse
        pv = JointState()
        pv.header.stamp = self.get_clock().now().to_msg()
        pv.name, pv.position = self.names, [float(p) for p in pulse]
        self.preview.publish(pv)
        if self.servo_pub is not None:
            from servo_controller_msgs.msg import ServoPosition, ServosPosition
            msg = ServosPosition()
            msg.duration, msg.position_unit = self.duration, "pulse"
            for n, p in zip(self.names, pulse):
                msg.position.append(ServoPosition(id=self.map.servo_id(n), position=float(p)))
            self.servo_pub.publish(msg)


def main():
    rclpy.init()
    node = ServoBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
