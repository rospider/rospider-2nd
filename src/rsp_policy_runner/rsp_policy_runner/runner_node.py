"""ROS 2 node: runs an exported v3 / v3V policy at the training rate.

  inputs   /imu (sensor_msgs/Imu), /cmd_vel (geometry_msgs/Twist), /joint_states,
           /rsp/front_scan (std_msgs/Float32MultiArray, v3V policies only)
  output   /rsp/gait_phase (std_msgs/Float32, the prior's phase [rad], for rsp_odom) and
           /rsp/joint_targets (sensor_msgs/JointState, position = target [rad]) always;
           the servo bridge that turns these into bus-servo commands is a separate step and
           is NOT part of this node. Nothing here can move the robot by itself.

Safety: starts disabled (parameter `enabled` false); joint targets are clipped to the URDF
limits x 0.95, rate-limited to the servo speed and low-pass filtered; if IMU or joint states
stop for `input_timeout` s the node holds the stance and stops the gait clock.

Parameters: policy_dir (folder with policy.onnx and policy.json), enabled, joint_source
(readback | command), imu_frame (base | imu: rotate /imu by imu_yaw_rad into base_link),
imu_yaw_rad, lowpass_hz, input_timeout, obs_log (CSV of observation and action per tick).
"""
from __future__ import annotations

import math
import pathlib
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32, Float32MultiArray

from .core import Contract, ObsBuilder, Safety, TripodPrior, quat_rotate_inverse

GRAVITY = np.array([0.0, 0.0, -1.0])
# URDF limits (src/rsp_description/urdf/rospider_walk.urdf), x 0.95 as soft_joint_pos_limit_factor
LIMITS = {"coxa": (-1.0, 1.5), "femur": (-1.75, 1.75), "tibla": (-1.75, 1.35)}
LIMITS_R_COXA = (-1.5, 1.0)


def _limits(names):
    lo, hi = [], []
    for n in names:
        part, leg, _ = n.split("_")
        a, b = LIMITS_R_COXA if (part == "coxa" and leg == "RF") else LIMITS[part]
        m, h = (a + b) / 2, (b - a) / 2 * 0.95
        lo.append(m - h)
        hi.append(m + h)
    return np.array(lo), np.array(hi)


class PolicyRunner(Node):
    def __init__(self):
        super().__init__("rsp_policy_runner")
        p = self.declare_parameter
        p("policy_dir", "")
        p("enabled", False)
        p("joint_source", "readback")
        p("imu_frame", "base")
        p("imu_yaw_rad", -math.pi / 2)
        p("lowpass_hz", 0.0)
        p("input_timeout", 0.2)
        p("obs_log", "")
        d = pathlib.Path(self.get_parameter("policy_dir").value)
        if not (d / "policy.onnx").exists() or not (d / "policy.json").exists():
            raise RuntimeError(f"policy_dir {d} needs policy.onnx and policy.json (rl/scripts/export_policy.py)")
        import onnxruntime as ort
        self.c = Contract.load(d / "policy.json")
        self.sess = ort.InferenceSession(str(d / "policy.onnx"), providers=["CPUExecutionProvider"])
        self.obs = ObsBuilder(self.c)
        self.prior = TripodPrior(self.c.joint_names, self.c.prior)
        self.dt = 1.0 / self.c.rate_hz
        lo, hi = _limits(self.c.joint_names)
        vel = float(self.c.raw.get("actuator", {}).get("velocity_limit", 5.82))
        self.safety = Safety(lo, hi, max_step=vel * self.dt,
                             lowpass_hz=float(self.get_parameter("lowpass_hz").value))
        n = len(self.c.joint_names)
        self.q, self.dq = self.c.default_pos.copy(), np.zeros(n)
        self.last_action = np.zeros(n)
        self.ang_vel, self.grav, self.cmd = np.zeros(3), GRAVITY.copy(), np.zeros(3)
        self.front = None
        self.t_imu = self.t_joint = 0.0
        yaw = float(self.get_parameter("imu_yaw_rad").value)
        self.R = np.eye(3) if self.get_parameter("imu_frame").value == "base" else np.array(
            [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        log = str(self.get_parameter("obs_log").value)
        self.log = open(log, "w") if log else None
        self.create_subscription(Imu, "/imu", self._imu, 10)
        self.create_subscription(Twist, "/cmd_vel", self._cmd, 10)
        self.create_subscription(JointState, "/joint_states", self._joints, 10)
        self.create_subscription(Float32MultiArray, "/rsp/front_scan", self._front, 10)
        self.pub = self.create_publisher(JointState, "/rsp/joint_targets", 10)
        # the gait clock, for the leg odometry (rsp_odom): which tripod the prior puts on the ground
        self.pub_phase = self.create_publisher(Float32, "/rsp/gait_phase", 10)
        self.create_timer(self.dt, self._tick)
        self.get_logger().info(f"policy {d}: obs {self.c.obs_dim}, {self.c.rate_hz:.0f} Hz, "
                               f"terms {[t['name'] for t in self.c.terms]}; enabled="
                               f"{self.get_parameter('enabled').value}")

    def _imu(self, m: Imu):
        self.ang_vel = self.R @ np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        q = m.orientation
        self.grav = self.R @ quat_rotate_inverse((q.x, q.y, q.z, q.w), GRAVITY)
        self.t_imu = time.monotonic()

    def _cmd(self, m: Twist):
        self.cmd = np.array([m.linear.x, m.linear.y, m.angular.z])

    def _joints(self, m: JointState):
        if self.get_parameter("joint_source").value != "readback":
            return
        idx = {n: i for i, n in enumerate(m.name)}
        for k, n in enumerate(self.c.joint_names):
            if n in idx:
                self.q[k] = m.position[idx[n]]
                if len(m.velocity) > idx[n]:
                    self.dq[k] = m.velocity[idx[n]]
        self.t_joint = time.monotonic()

    def _front(self, m: Float32MultiArray):
        self.front = np.asarray(m.data, dtype=np.float64)

    def _tick(self):
        if not self.get_parameter("enabled").value:
            return
        now = time.monotonic()
        stale = (now - self.t_imu > self.get_parameter("input_timeout").value
                 or (self.get_parameter("joint_source").value == "readback"
                     and now - self.t_joint > self.get_parameter("input_timeout").value))
        cmd = np.zeros(3) if stale else self.cmd
        values = {"base_ang_vel": self.ang_vel, "projected_gravity": self.grav, "velocity_commands": cmd,
                  "joint_pos": self.q - self.c.default_pos, "joint_vel": self.dq, "actions": self.last_action,
                  "gait_phase": self.prior.phase_obs()}
        if any(t["name"] == "front_scan" for t in self.c.terms):
            size = self.c.term_size("front_scan")
            values["front_scan"] = self.front if self.front is not None and self.front.size == size else np.zeros(size)
        obs = self.obs.build(values)
        action = self.sess.run(None, {"obs": obs[None, :]})[0][0].astype(np.float64)
        if stale:
            action[:] = 0.0
        prior = self.prior.step(self.dt, cmd)
        target = self.safety.apply(self.c.default_pos + prior + self.c.scale * action, self.dt)
        self.last_action = action
        if self.get_parameter("joint_source").value == "command":
            self.dq = (target - self.q) / self.dt
            self.q = target.copy()
        if self.log:
            self.log.write(",".join(f"{v:.5f}" for v in np.concatenate([obs, action])) + "\n")
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name, msg.position = list(self.c.joint_names), [float(v) for v in target]
        self.pub.publish(msg)
        self.pub_phase.publish(Float32(data=float(self.prior.phase)))


def main():
    rclpy.init()
    node = PolicyRunner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
