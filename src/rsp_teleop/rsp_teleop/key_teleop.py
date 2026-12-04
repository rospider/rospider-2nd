"""ROS 2 node: drive with the keyboard, WASD (board-plan.md 2; 12/04 user request). Run it in a terminal
of its own (it reads that terminal's keys):

  robot (board.launch.py teleop:=none):   ros2 run rsp_teleop key_teleop --ros-args -r __ns:=/rsp
  simulator:                              tools/sim_drive.sh   (or remap cmd_vel_teleop:=/cmd_vel)

  hold mode (default): moves while a key is held, stops when it is let go
    w / s   forward / backward          a / d   turn left / right          q / e   step left / right
    1 2 3   speed 40 / 70 / 100 %       space   stop now                   p   stop latch on / off
    Ctrl-C  quit (sends zero)
  step mode (mode:=step): every press changes the command one step and it stays; space = zero

A terminal gives no "key released": in hold mode a key counts as held while its auto-repeat keeps
coming, `hold_s` [0.6 s] after the last one (the first auto-repeat comes 0.25-0.5 s after the press).
Publishes cmd_vel_teleop at `rate` [20 Hz], also when zero, so cmd_gate keeps teleop's priority over
Nav2 while this node runs. The limits are the policy's (cmd_gate): vx -0.10..0.18, |vy| 0.08, |wz| 0.5.
"""
from __future__ import annotations

import select
import sys
import termios
import time
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool

from .core import LEVELS, hold_command, key_command


class KeyTeleop(Node):
    def __init__(self):
        super().__init__("key_teleop")
        self.declare_parameter("limits", [-0.10, 0.18, 0.08, 0.5])
        self.declare_parameter("mode", "hold")
        self.declare_parameter("hold_s", 0.6)
        self.declare_parameter("rate", 20.0)
        self.limits = list(self.get_parameter("limits").value)
        self.mode = self.get_parameter("mode").value
        self.hold_s = float(self.get_parameter("hold_s").value)
        self.period = 1.0 / float(self.get_parameter("rate").value)
        self.cmd, self.stopped, self.level, self.seen = (0.0, 0.0, 0.0), False, 0.7, {}
        self.pub = self.create_publisher(Twist, "cmd_vel_teleop", 10)
        self.pub_stop = self.create_publisher(Bool, "stop", 10)

    def send(self):
        if self.mode == "hold":
            self.cmd = hold_command(self.seen, time.monotonic(), self.level, self.limits, self.hold_s)
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = self.cmd
        self.pub.publish(m)

    def key(self, k: str):
        k = k.lower()
        if k == "p":
            self.stopped = not self.stopped
            self.pub_stop.publish(Bool(data=self.stopped))
        elif k in LEVELS:
            self.level = LEVELS[k]
        elif self.mode == "hold":
            if k == " ":
                self.seen.clear()
            else:
                self.seen[k] = time.monotonic()
        else:
            self.cmd = key_command(self.cmd, k, self.limits)

    def status(self):
        print(f"\r[{self.mode}] speed {int(self.level * 100):3d} %   vx {self.cmd[0]:+.2f} m/s  vy {self.cmd[1]:+.2f} m/s  "
              f"wz {self.cmd[2]:+.2f} rad/s  {'STOP' if self.stopped else '    '}   ", end="", flush=True)


def main():
    rclpy.init()
    node = KeyTeleop()
    if not sys.stdin.isatty():
        print("key_teleop needs a terminal (run it with a TTY, e.g. `docker compose run` without -T)")
        return
    old = termios.tcgetattr(sys.stdin)
    print(__doc__.split("\n\n")[1])
    t_next = time.monotonic()
    try:
        tty.setcbreak(sys.stdin.fileno())
        while rclpy.ok():
            if select.select([sys.stdin], [], [], 0.02)[0]:
                k = sys.stdin.read(1)
                if k == "\x03":
                    break
                node.key(k)
            if time.monotonic() >= t_next:
                t_next += node.period
                node.send()
                node.status()
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    finally:
        node.seen.clear()
        node.cmd = (0.0, 0.0, 0.0)
        node.mode = "step"                # send exactly zero
        try:
            node.send()
        except Exception:  # noqa: BLE001  Ctrl-C already shut rclpy down: the gate's timeout gives zero anyway
            pass
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        print()
        node.destroy_node()
        rclpy.try_shutdown()
