"""ROS 2 node: joint states of the servo driver -> joint states with velocity.

  input    joint_states_in (sensor_msgs/JointState; position only is enough)
  output   joint_states (sensor_msgs/JointState: the joints listed in `joints`, in that order,
           or all joints as they come when the list is empty; velocity filled in)

On ROSpider the vendor joint states are the last COMMANDED positions, not measurements (the
servo driver records what it sent; docs/design/sensors.md). That is said in the parameter
`source` and passed on in header.frame_id so that a consumer or a bag shows it.

Parameters: joints [names, empty = all], velocity_lowpass_hz [0 = plain difference],
source [commanded | measured].
"""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState

from .core import JointVelocity


class JointStateAdapter(Node):
    def __init__(self):
        super().__init__("joint_state_adapter")
        self.declare_parameter("joints", [""])
        self.declare_parameter("velocity_lowpass_hz", 0.0)
        self.declare_parameter("source", "commanded")
        self.joints = [j for j in self.get_parameter("joints").value if j]
        self.vel = JointVelocity(float(self.get_parameter("velocity_lowpass_hz").value))
        self.source = self.get_parameter("source").value
        self.pub = self.create_publisher(JointState, "joint_states", 10)
        self.create_subscription(JointState, "joint_states_in", self._on, 10)

    def _on(self, m: JointState):
        names = self.joints or list(m.name)
        idx = {n: i for i, n in enumerate(m.name)}
        missing = [n for n in names if n not in idx]
        if missing:
            self.get_logger().warn(f"joints missing in the input: {missing}", throttle_duration_sec=5.0)
            return
        q = [m.position[idx[n]] for n in names]
        stamp = Time.from_msg(m.header.stamp)
        t = (stamp if stamp.nanoseconds else self.get_clock().now()).nanoseconds * 1e-9
        out = JointState()
        out.header.stamp = m.header.stamp if stamp.nanoseconds else self.get_clock().now().to_msg()
        out.header.frame_id = self.source
        out.name, out.position = names, q
        out.velocity = self.vel.update(t, q).tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    node = JointStateAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
