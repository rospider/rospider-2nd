"""ROS 2 node: the one door through which a velocity command reaches the walking policy on the
robot (docs/design/robot-stack.md 4). Nav2, the stairs segment and a teleop all publish on
`cmd_in`; the policy runner reads `cmd_out`.

  cmd_in       [/cmd_vel]  geometry_msgs/Twist (Nav2, the stairs segment)
  cmd_teleop   [cmd_vel_teleop, in the namespace] geometry_msgs/Twist (rsp_teleop): while it is
               fresh (teleop_timeout) it wins over cmd_in, so a person can always take over
  cmd_out      [cmd_vel, in the node's namespace: /rsp/cmd_vel]
  stop         (std_msgs/Bool) true: zero goes out until false arrives
  source       (std_msgs/String) which input is going out: teleop, nav, none, stop; on each change and
               once a second (a page opened later, rsp_dashboard, learns it without waiting for a change)

What it does, the same as the simulator end of the link (rsp_sim_io/sim_bridge.py), so that the
policy sees the same commands in both:
  limits [vx min, vx max, |vy|, |wz|] = [-0.10, 0.18, 0.08, 0.5]: the range the policy was trained on
  dead [0.02 m/s, 0.05 rad/s]: a smaller command is sent as zero (the policy was not evaluated below 0.05 m/s)
  timeout [0.5 s]: an older command is sent as zero
It sends at 20 Hz whether or not a command arrives, so the runner's own timeout never hides a
dead publisher.
"""
from __future__ import annotations

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool, String


def pick(now, t_teleop, t_nav, teleop_timeout, timeout, stop) -> str:
    """Which input goes out: 'stop', 'teleop' (fresh teleop beats nav), 'nav', or 'none' (zero)."""
    if stop:
        return "stop"
    if t_teleop is not None and now - t_teleop <= teleop_timeout:
        return "teleop"
    if t_nav is not None and now - t_nav <= timeout:
        return "nav"
    return "none"


def gate(v, limits, dead):
    """v: (vx, vy, wz). Returns the command that is sent on."""
    lo, hi, vy, wz = limits
    out = (min(max(v[0], lo), hi), min(max(v[1], -vy), vy), min(max(v[2], -wz), wz))
    if abs(out[0]) < dead[0] and abs(out[1]) < dead[0] and abs(out[2]) < dead[1]:
        return (0.0, 0.0, 0.0)
    return out


class CmdGate(Node):
    def __init__(self):
        super().__init__("cmd_gate")
        p = self.declare_parameter
        p("cmd_in", "/cmd_vel")
        p("limits", [-0.10, 0.18, 0.08, 0.5])
        p("dead", [0.02, 0.05])
        p("timeout", 0.5)
        p("cmd_teleop", "cmd_vel_teleop")
        p("teleop_timeout", 0.3)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.limits, self.dead, self.timeout = list(g("limits")), list(g("dead")), float(g("timeout"))
        self.teleop_timeout = float(g("teleop_timeout"))
        self.cmd = {"nav": (0.0, 0.0, 0.0), "teleop": (0.0, 0.0, 0.0)}
        self.t = {"nav": None, "teleop": None}
        self.stop, self.source, self.k = False, "", 0
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.pub_source = self.create_publisher(String, "source", 10)
        self.create_subscription(Twist, g("cmd_in"), lambda m: self._cmd("nav", m), 10)
        self.create_subscription(Twist, g("cmd_teleop"), lambda m: self._cmd("teleop", m), 10)
        self.create_subscription(Bool, "stop", lambda m: setattr(self, "stop", bool(m.data)), 10)
        self.create_timer(0.05, self._send)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _cmd(self, which: str, m: Twist):
        self.cmd[which] = gate((m.linear.x, m.linear.y, m.angular.z), self.limits, self.dead)
        self.t[which] = self._now()

    def _send(self):
        src = pick(self._now(), self.t["teleop"], self.t["nav"], self.teleop_timeout, self.timeout, self.stop)
        v = self.cmd[src] if src in self.cmd else (0.0, 0.0, 0.0)
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = v
        self.pub.publish(m)
        self.k += 1
        if src != self.source:
            self.source = src
            self.get_logger().info(f"command source: {src}")
            self.pub_source.publish(String(data=src))
        elif self.k % 20 == 0:
            self.pub_source.publish(String(data=src))


def main():
    rclpy.init()
    node = CmdGate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
