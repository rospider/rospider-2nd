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

Start (`start_s`, default 2 s): the output begins at the pose the robot is in and moves to the
target over `start_s` (servo_map.PulseGuard). The pose comes from `joint_states`, which on the
robot are the vendor's last COMMANDED positions (the vendor does not read back; measured
2026-11-17: within 6 pulses of the real position while standing with torque on). If the legs
were moved with torque off, or the servo table's direction of a joint differs from the vendor's,
that pose is wrong for the joint and its first move is not slowed. Nothing is sent until
joint_states with all joints arrived. start_s 0 = the first target goes out as it is.

Restart after a pause (12/06, real robot): the guard's memory of the last pulses was set only once, at the
node's start. After the page's torque-off the legs sank, and the next stand's first command went out from the
OLD pose: the legs jumped toward it at top speed, then moved to the stand. Now, when no target came for
`resync_s` [0.5 s], the next target starts a new blend from the pose the robot is in (joint_states: on our
board driver the commanded pose, or the measured one while limp). joint_states are followed all the time.
"""
from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .core import urdf_joint_limits
from .servo_map import PulseGuard, ServoMap


class ServoBridge(Node):
    def __init__(self):
        super().__init__("rsp_servo_bridge")
        self.declare_parameter("armed", False)
        # rate_hz = policy.json policy_rate_hz (the runner's tick). The step limit and the servo
        # move time follow it; 0 for max_pulse_step / duration means "derive from rate_hz".
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("max_pulse_step", 0)
        self.declare_parameter("duration", 0.0)
        self.declare_parameter("start_s", 2.0)
        self.declare_parameter("resync_s", 0.5)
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
        start_s = float(self.get_parameter("start_s").value)
        self.guard = PulseGuard(self.step, int(math.ceil(start_s * rate)))
        self.current = None
        self.resync_s = float(self.get_parameter("resync_s").value)
        self.t_target = None                          # monotonic time of the last target
        self.create_subscription(JointState, "joint_targets", self._on_target, 10)
        self.create_subscription(JointState, "joint_states", self._on_state, 10)
        self.preview = self.create_publisher(JointState, "servo_preview", 10)
        self.servo_pub = None
        if self.get_parameter("armed").value:
            from servo_controller_msgs.msg import ServosPosition  # official message package
            self.servo_pub = self.create_publisher(ServosPosition, "servo_command", 10)
        self.get_logger().warn(f"servo bridge: armed={self.servo_pub is not None} "
                               f"({'publishing servo_command' if self.servo_pub else 'dry run, servo_preview only'}), "
                               f"{rate:.2f} Hz, step {self.step:.0f} pulses, move time {self.duration:.3f} s, "
                               f"start over {start_s:.1f} s")

    def _on_state(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in self.names):
            self.current = np.array([self.map.rad_to_pulse(n, m.position[idx[n]]) for n in self.names], dtype=float)

    def _on_target(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        angle = np.array([m.position[idx[n]] if n in idx else np.nan for n in self.names])
        angle = np.clip(angle, self.lo, self.hi)
        target = np.array([self.map.rad_to_pulse(n, a) if np.isfinite(a) else np.nan
                           for n, a in zip(self.names, angle)], dtype=float)
        now = time.monotonic()
        if (self.resync_s > 0 and self.guard.last is not None and self.t_target is not None
                and now - self.t_target > self.resync_s and self.current is not None):
            self.guard.last, self.guard.origin, self.guard.n = None, None, 0     # start again from where it is
        self.t_target = now
        first = self.guard.last is None
        pulse = self.guard.apply(target, self.current)
        if pulse is None:
            if self.current is None and self.guard.start_ticks > 0:
                self.get_logger().warn("servo bridge: waiting for joint_states with all joints (the start pose)",
                                       throttle_duration_sec=2.0)
            return
        if first:
            far = np.abs(target - self.guard.origin)
            self.get_logger().warn(f"servo bridge: start, farthest joint {self.names[int(np.argmax(far))]} "
                                   f"{far.max():.0f} pulses from its target")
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
