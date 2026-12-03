"""ROS 2 node: the arm's motion (board-plan.md 4). It is the only node that sends arm targets.

  joint_states  [/controller_manager/joint_states] sensor_msgs/JointState, joint1..joint5: where the
                arm is (the vendor reports the last COMMANDED positions; every move starts there)
  goal_pose     std_msgs/String: a named pose from `poses` (walk, view_ahead, ...)
  goal_joints   sensor_msgs/JointState: joint angles [rad] by name
  trajectory    trajectory_msgs/JointTrajectory: a planned pass (seam_node); first a move to its
                first point at `max_speed`, then its points at their time_from_start
  stop          std_msgs/Bool: true = hold where it is now and drop the rest
  joint_targets -> sensor_msgs/JointState for the arm's servo bridge (servos_arm.yaml), `rate` Hz
                while moving
  busy          -> std_msgs/Bool

Nothing reaches the servos unless the arm's servo bridge runs with armed true (arm.launch.py).
Parameters: urdf, joints [joint1..joint5], rate [20], max_speed [0.4 rad/s], poses (name -> 5 angles
as a flat list "name: [..]" in arm.yaml).
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory

from .kinematics import ARM_JOINTS
from .motion import joint_move, max_speed_of, resample


class ArmNode(Node):
    def __init__(self):
        super().__init__("arm", allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
        g = lambda n, d: self.get_parameter_or(n, rclpy.Parameter(n, value=d)).value  # noqa: E731
        self.joints = list(g("joints", list(ARM_JOINTS)))
        self.rate, self.max_speed = float(g("rate", 20.0)), float(g("max_speed", 0.4))
        self.poses = {}
        for name, p in self.get_parameters_by_prefix("poses").items():
            if len(p.value) != len(self.joints):
                raise RuntimeError(f"pose {name}: {len(p.value)} angles for {len(self.joints)} joints")
            self.poses[name] = np.array(p.value, float)
        self.q, self.queue = None, []
        self.pub = self.create_publisher(JointState, "joint_targets", 10)
        self.pub_busy = self.create_publisher(Bool, "busy", 10)
        self.create_subscription(JointState, "joint_states", self._state, 10)
        self.create_subscription(String, "goal_pose", self._pose, 10)
        self.create_subscription(JointState, "goal_joints", self._joints, 10)
        self.create_subscription(JointTrajectory, "trajectory", self._traj, 10)
        self.create_subscription(Bool, "stop", self._stop, 10)
        self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info(f"arm: poses {sorted(self.poses)}, max {self.max_speed} rad/s, {self.rate} Hz")

    def _state(self, m: JointState):
        if self.queue:          # while moving, our own targets are the better estimate
            return
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in self.joints):
            self.q = np.array([m.position[idx[n]] for n in self.joints])

    def _go(self, goal, then=None):
        if self.q is None:
            self.get_logger().error("arm: no joint_states with joint1..joint5 yet, not moving")
            return
        start = self.queue[0] if self.queue else self.q
        path = joint_move(start, goal, self.max_speed, self.rate)
        self.queue = list(path) + (list(then) if then is not None else [])

    def _pose(self, m: String):
        if m.data not in self.poses:
            self.get_logger().error(f"arm: unknown pose {m.data!r}; known: {sorted(self.poses)}")
            return
        self._go(self.poses[m.data])

    def _joints(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        base = self.queue[-1] if self.queue else self.q
        if base is None:
            return
        self._go(np.array([m.position[idx[n]] if n in idx else base[k] for k, n in enumerate(self.joints)]))

    def _traj(self, m: JointTrajectory):
        idx = [list(m.joint_names).index(n) for n in self.joints]
        t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in m.points])
        Q = np.array([[p.positions[i] for i in idx] for p in m.points])
        path = resample(t - t[0], Q, self.rate)
        v = max_speed_of(path, self.rate)
        if v > 2.0 * self.max_speed:
            self.get_logger().error(f"arm: trajectory needs {v:.2f} rad/s, over twice max_speed; not moving")
            return
        self._go(path[0], then=path[1:])
        self.get_logger().info(f"arm: trajectory of {len(path)} targets ({len(path) / self.rate:.1f} s)")

    def _stop(self, m: Bool):
        if m.data and self.queue:
            self.q, self.queue = self.queue[0], []
            self.get_logger().warn("arm: stopped")

    def _tick(self):
        if not self.queue:
            return
        q = self.queue.pop(0)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name, msg.position = list(self.joints), [float(v) for v in q]
        self.pub.publish(msg)
        if not self.queue:
            self.q = q
        self.pub_busy.publish(Bool(data=bool(self.queue)))


def main():
    rclpy.init()
    node = ArmNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
