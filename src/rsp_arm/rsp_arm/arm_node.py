"""ROS 2 node: the arm's motion (board-plan.md 4, 10). It is the only node that sends arm targets.

  joint_states  [/controller_manager/joint_states] sensor_msgs/JointState, joint1..joint5: where the
                arm is (the vendor reports the last COMMANDED positions; every move starts there)
  goal_pose     std_msgs/String: a named pose from `poses` (walk, view_ahead, ...)
  goal_joints   sensor_msgs/JointState: joint angles [rad] by name
  trajectory    trajectory_msgs/JointTrajectory: a planned pass (seam_node); first a move to its
                first point at `max_speed`, then its points at their time_from_start
  stop          std_msgs/Bool: true = hold where it is now and drop the rest
  tip_offset    geometry_msgs/Vector3Stamped (base_link): seam_node's in-pass correction; every target
                until the end of the trajectory is solved again with its tip moved by it (needs `tool`)
  joint_targets -> sensor_msgs/JointState for the arm's servo bridge (servos_arm.yaml), `rate` Hz
                while moving
  joint_now     -> sensor_msgs/JointState: where the arm should be NOW. With lead_s > 0 the
                targets (and so the vendor's joint_states) run lead_s ahead of the arm; seam_node
                takes the gap from this topic
  busy          -> std_msgs/Bool

Interpolation on the bus (tools/arm_interp_sim.py; the bus takes whole pulses and a move time):
  lattice [true]  a trajectory's rows are turned into whole pulses so the TOOL TIP is nearest its
                  planned place (motion.lattice_pulses: best of the 16 floor / ceil combinations of
                  joints 1-4) instead of each joint rounded on its own. Servo model: pass side error
                  0.61 -> 0.22 mm with whole-pulse servos; never worse.
  lead_s [0.0]    targets go out lead_s ahead, and the servo bridge's move time must be lead_s
                  (arm.launch.py sets both from one argument). Smooth only if the servo moves finer
                  than one pulse inside (model: stopped 41 -> 0 % of the pass); if it holds whole
                  pulses only, the side error grows (0.6 -> 1.4 mm). Off until measured on the robot
                  (board-plan.md 10).

Nothing reaches the servos unless the arm's servo bridge runs with armed true (arm.launch.py).
Parameters: urdf, servo_map, tool (as seam_node; needed for lattice), joints [joint1..joint5],
rate [20], max_speed [0.4 rad/s], lead_s, lattice, poses (name -> 5 angles in arm.yaml).
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory

from .kinematics import ARM_JOINTS, Arm
from .motion import joint_move, lattice_pulses, lead_index, max_speed_of, resample


class ArmNode(Node):
    def __init__(self):
        super().__init__("arm", allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
        g = lambda n, d: self.get_parameter_or(n, rclpy.Parameter(n, value=d)).value  # noqa: E731
        self.joints = list(g("joints", list(ARM_JOINTS)))
        self.rate, self.max_speed = float(g("rate", 20.0)), float(g("max_speed", 0.4))
        self.k = int(round(float(g("lead_s", 0.0)) * self.rate))
        self.poses = {}
        for name, p in self.get_parameters_by_prefix("poses").items():
            if len(p.value) != len(self.joints):
                raise RuntimeError(f"pose {name}: {len(p.value)} angles for {len(self.joints)} joints")
            self.poses[name] = np.array(p.value, float)
        self.tool, self.pulse = None, None
        if bool(g("lattice", True)):
            self._setup_lattice(g("urdf", ""), g("servo_map", ""), [float(v) for v in g("tool", [0.0, 0.0, 0.0])])
        self.q, self.queue, self.settle = None, [], 0
        self.pub = self.create_publisher(JointState, "joint_targets", 10)
        self.pub_now = self.create_publisher(JointState, "joint_now", 10)
        self.pub_busy = self.create_publisher(Bool, "busy", 10)
        self.create_subscription(JointState, "joint_states", self._state, 10)
        self.create_subscription(String, "goal_pose", self._pose, 10)
        self.create_subscription(JointState, "goal_joints", self._joints, 10)
        self.create_subscription(JointTrajectory, "trajectory", self._traj, 10)
        self.create_subscription(Bool, "stop", self._stop, 10)
        # tip_offset (seam_node's in-pass correction, base_link): each target is solved again for its tip
        # moved by it, at the same tool pitch, from the last angles sent (needs `tool`)
        self.offset, self.q_sent, self.ik_fail = np.zeros(3), None, 0
        self.create_subscription(Vector3Stamped, "tip_offset", self._offset, 10)
        self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info(f"arm: poses {sorted(self.poses)}, max {self.max_speed} rad/s, {self.rate} Hz, "
                               f"lead {self.k / self.rate:.2f} s, lattice {'on' if self.tool else 'off'}")

    def _setup_lattice(self, urdf: str, servo_map: str, tool: list):
        if not urdf or not servo_map:
            self.get_logger().warn("arm: lattice needs urdf and servo_map; off")
            return
        with open(servo_map) as f:
            d = yaml.safe_load(f)
        js = [d["joints"][n] for n in self.joints]
        # the pulse grid is integer multiples of one pulse only for direction +1 / -1 and whole offsets
        if any(float(j.get("offset", 0)) != int(j.get("offset", 0)) for j in js) or float(d["center"]) != int(d["center"]):
            self.get_logger().warn("arm: a servo offset is not a whole pulse; lattice off")
            return
        self.pulse = math.radians(float(d["range_deg"])) / int(d["ticks"])
        self.tool = Arm(urdf, tool=tuple(tool) if any(tool) else 0.0)

    def _state(self, m: JointState):
        if self.queue or self.settle:   # while moving, our own targets are the better estimate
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

    def _offset(self, m: Vector3Stamped):
        if self.queue and self.tool is not None:
            self.offset = np.array([m.vector.x, m.vector.y, m.vector.z])

    def _shifted(self, q):
        if self.tool is None or not self.offset.any():
            return q
        pos_pitch = self.tool.pose(q)
        q_new, ok = self.tool.ik(pos_pitch[:3] + self.offset, float(pos_pitch[3]), q if self.q_sent is None else self.q_sent)
        if not ok:
            # hold the last shifted target for a few ticks rather than jump back by the offset; if it keeps
            # failing, drop the offset and go on with the plan (review 4: holding while joint_now moves on kept
            # the arc on at one spot)
            self.ik_fail += 1
            if self.ik_fail > 3:
                self.get_logger().warn(f"arm: tip_offset {np.round(self.offset * 1000, 1).tolist()} mm cannot be solved; dropped")
                self.offset, self.ik_fail = np.zeros(3), 0
                return q
            return q if self.q_sent is None else self.q_sent
        self.ik_fail = 0
        if self.pulse is not None:                      # whole pulses chosen for the tip, as the plan's (lattice)
            q_new = lattice_pulses(self.tool, q_new[None, :], self.pulse)[0] * self.pulse
        return q_new

    def _traj(self, m: JointTrajectory):
        self.offset = np.zeros(3)
        idx = [list(m.joint_names).index(n) for n in self.joints]
        t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in m.points])
        Q = np.array([[p.positions[i] for i in idx] for p in m.points])
        path = resample(t - t[0], Q, self.rate)
        v = max_speed_of(path, self.rate)
        if v > 2.0 * self.max_speed:
            self.get_logger().error(f"arm: trajectory needs {v:.2f} rad/s, over twice max_speed; not moving")
            return
        if self.tool is not None:
            path = lattice_pulses(self.tool, path, self.pulse) * self.pulse
        self._go(path[0], then=path[1:])
        self.get_logger().info(f"arm: trajectory of {len(path)} targets ({len(path) / self.rate:.1f} s)")

    def _stop(self, m: Bool):
        if m.data and self.queue:
            self.q, self.queue = self.queue[0], []
            self.offset, self.q_sent = np.zeros(3), None
            self._send(self.pub, self.q)        # the servo was sent ahead: back to where it is now
            self.settle = max(self.k, 1)
            self.get_logger().warn("arm: stopped")

    def _send(self, pub, q):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name, msg.position = list(self.joints), [float(v) for v in q]
        pub.publish(msg)

    def _tick(self):
        if not self.queue:
            if self.settle:                     # the last target was sent ahead; it arrives now
                self.settle -= 1
                self.pub_busy.publish(Bool(data=self.settle > 0))
            return
        target = self._shifted(self.queue[lead_index(0, self.k, len(self.queue))])
        self._send(self.pub, target)
        self.q_sent = target
        now = self.queue.pop(0)
        self._send(self.pub_now, now)
        if not self.queue:
            self.q, self.settle = target, self.k
            self.offset, self.q_sent = np.zeros(3), None
        self.pub_busy.publish(Bool(data=bool(self.queue) or self.settle > 0))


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
