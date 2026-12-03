"""ROS 2 node: gamepad -> velocity command for the walking policy (board-plan.md 2).

  joy       [/ros_robot_controller/joy] sensor_msgs/Joy (the vendor board driver publishes it)
  cmd_vel   [cmd_vel_teleop, in the namespace] geometry_msgs/Twist, 20 Hz while the dead-man is held
  stop      [stop, in the namespace] std_msgs/Bool: select = true (latched), start = false

The command goes to cmd_gate (rsp_nav), which gives it priority over Nav2 and applies the
policy's limits and the timeout. Releasing the dead-man sends one zero and then nothing: the
gate times out to zero (or hands back to Nav2 if it is running).

Parameters: the fields of core.JoyMap (axis / button indices, speeds at full stick, slow), rate [20].
"""
from __future__ import annotations

import time
from dataclasses import fields

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool

from .core import JoyMap, StopLatch, joy_command


class JoyTeleop(Node):
    def __init__(self):
        super().__init__("joy_teleop")
        self.declare_parameter("joy", "/ros_robot_controller/joy")
        self.declare_parameter("rate", 20.0)
        kw = {}
        for f in fields(JoyMap):
            self.declare_parameter(f.name, f.default)
            kw[f.name] = self.get_parameter(f.name).value
        self.map = JoyMap(**kw)
        self.latch = StopLatch(self.map.stop, self.map.resume)
        self.held, self.cmd, self.t_joy = False, (0.0, 0.0, 0.0), 0.0
        self.pub = self.create_publisher(Twist, "cmd_vel_teleop", 10)
        self.pub_stop = self.create_publisher(Bool, "stop", 10)
        self.create_subscription(Joy, self.get_parameter("joy").value, self._joy, 10)
        self.create_timer(1.0 / float(self.get_parameter("rate").value), self._send)
        self.get_logger().info("joy teleop: hold L1 to walk (R1 = full speed), select = stop, start = resume")

    def _joy(self, m: Joy):
        changed = self.latch.update(m.buttons)
        if changed is not None:
            self.pub_stop.publish(Bool(data=changed))
            self.get_logger().warn("STOP latched" if changed else "stop released")
        was = self.held
        self.held, self.cmd = joy_command(m.axes, m.buttons, self.map)
        self.t_joy = time.monotonic()
        if was and not self.held:
            self.pub.publish(Twist())      # one zero on release

    def _send(self):
        # a receiver that stopped publishing (out of range, unplugged) must not keep the robot walking
        if not self.held or time.monotonic() - self.t_joy > 0.5:
            return
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = self.cmd
        self.pub.publish(m)


def main():
    rclpy.init()
    node = JoyTeleop()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
