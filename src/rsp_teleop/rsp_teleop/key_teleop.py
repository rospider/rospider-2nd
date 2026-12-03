"""ROS 2 node: keyboard -> velocity command, for when there is no gamepad (board-plan.md 2).
Run it in a terminal of its own (it reads the keys of that terminal):

  ros2 run rsp_teleop key_teleop --ros-args -r __ns:=/rsp

  w / x   faster forward / backward (0.03 m/s a press)
  a / d   step left / right (0.02 m/s)
  q / e   turn left / right (0.1 rad/s)
  s, space   all zero        p   stop latch on / off (std_msgs/Bool on `stop`)    Ctrl-C  quit (sends zero)

Publishes cmd_vel_teleop at 10 Hz, also when zero, so cmd_gate keeps teleop's priority over Nav2
while this node runs. The limits are the policy's (cmd_gate).
"""
from __future__ import annotations

import select
import sys
import termios
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool

from .core import key_command


class KeyTeleop(Node):
    def __init__(self):
        super().__init__("key_teleop")
        self.declare_parameter("limits", [-0.10, 0.18, 0.08, 0.5])
        self.limits = list(self.get_parameter("limits").value)
        self.cmd, self.stopped = (0.0, 0.0, 0.0), False
        self.pub = self.create_publisher(Twist, "cmd_vel_teleop", 10)
        self.pub_stop = self.create_publisher(Bool, "stop", 10)

    def send(self):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = self.cmd
        self.pub.publish(m)

    def key(self, k: str):
        if k == "p":
            self.stopped = not self.stopped
            self.pub_stop.publish(Bool(data=self.stopped))
        else:
            self.cmd = key_command(self.cmd, k, self.limits)
        print(f"\rvx {self.cmd[0]:+.2f}  vy {self.cmd[1]:+.2f}  wz {self.cmd[2]:+.2f}  "
              f"{'STOP' if self.stopped else '    '}   ", end="", flush=True)


def main():
    rclpy.init()
    node = KeyTeleop()
    old = termios.tcgetattr(sys.stdin)
    print(__doc__.split("\n\n")[1])
    try:
        tty.setcbreak(sys.stdin.fileno())
        while rclpy.ok():
            if select.select([sys.stdin], [], [], 0.1)[0]:
                k = sys.stdin.read(1)
                if k == "\x03":
                    break
                node.key(k)
            node.send()
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd = (0.0, 0.0, 0.0)
        node.send()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        node.destroy_node()
        rclpy.try_shutdown()
