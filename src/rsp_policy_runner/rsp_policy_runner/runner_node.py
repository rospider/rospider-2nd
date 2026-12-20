"""ROS 2 node: runs an exported v3 / v3V policy at the training rate.

  inputs   imu (sensor_msgs/Imu in the base frame, with orientation: rsp_sensors imu_adapter),
           cmd_vel (geometry_msgs/Twist), joint_states (with velocity: rsp_sensors
           joint_state_adapter), front_scan (std_msgs/Float32MultiArray, policies with a map)
  output   gait_phase (std_msgs/Float32, the prior's phase [rad], for rsp_odom) and
           joint_targets (sensor_msgs/JointState, position = target [rad]) always;
           the servo bridge that turns these into bus-servo commands is a separate step and
           is NOT part of this node. Nothing here can move the robot by itself.

Topic names are relative: the launch file remaps them (rsp_bringup).

Safety: starts disabled (parameter `enabled` false); joint targets are clipped to the limits of
the URDF given in `urdf`, shrunk by `limit_factor`, rate-limited to the servo speed and low-pass filtered; if IMU or joint states
stop for `input_timeout` s the node holds the stance and stops the gait clock.

Parameters: policy_dir (folder with policy.onnx and policy.json), urdf (file with the joint
limits), limit_factor [0.95, as in training], enabled, joint_source (readback: joint_states |
command: the node's own last target), residual_scale [1.0: share of the policy's correction
that is applied, 0 = the tripod prior alone; can be changed while running], lowpass_hz, input_timeout,
cmd_timeout [0.5 s without cmd_vel = zero command; 0 = keep the last command], gait_hz [step rate of
the gait clock; 0 = the rate in policy.json; only for a policy trained over a range of rates, RSP_CLOCK_HZ;
can be changed while running], obs_log (CSV of observation and action per tick),
heading_hold [false: while the command asks for motion with no turn, keep the IMU yaw it started at and
make the turn command from the error, as the training command did on the stair set (perception.HeadingHold,
12/16: r1i turns about 0.5 deg/s left otherwise); can be changed while running], heading_k [1.0],
heading_wz_max [0.3 rad/s].
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32, Float32MultiArray

from .core import Contract, ObsBuilder, Safety, TripodPrior, quat_rotate_inverse, urdf_joint_limits
from .perception import HeadingHold, yaw_of

GRAVITY = np.array([0.0, 0.0, -1.0])


class PolicyRunner(Node):
    def __init__(self):
        super().__init__("rsp_policy_runner")
        p = self.declare_parameter
        p("policy_dir", "")
        p("enabled", False)
        p("joint_source", "readback")
        p("urdf", "")
        p("limit_factor", 0.95)
        p("residual_scale", 1.0)
        p("lowpass_hz", 0.0)
        p("input_timeout", 0.2)
        p("cmd_timeout", 0.5)
        p("gait_hz", 0.0)
        p("obs_log", "")
        p("heading_hold", False)
        p("heading_k", 1.0)
        p("heading_wz_max", 0.3)
        d = pathlib.Path(self.get_parameter("policy_dir").value)
        if not (d / "policy.onnx").exists() or not (d / "policy.json").exists():
            raise RuntimeError(f"policy_dir {d} needs policy.onnx and policy.json (rl/scripts/export_policy.py)")
        import onnxruntime as ort
        self.c = Contract.load(d / "policy.json")
        self.sess = ort.InferenceSession(str(d / "policy.onnx"), providers=["CPUExecutionProvider"])
        self.obs = ObsBuilder(self.c)
        self.prior = TripodPrior(self.c.joint_names, self.c.prior)
        self.dt = 1.0 / self.c.rate_hz
        if not self.get_parameter("urdf").value:
            raise RuntimeError("parameter urdf is required (the joint limits are read from it)")
        lo, hi = urdf_joint_limits(self.get_parameter("urdf").value, self.c.joint_names,
                                   float(self.get_parameter("limit_factor").value))
        vel = float(self.c.raw.get("actuator", {}).get("velocity_limit", 5.82))
        self.safety = Safety(lo, hi, max_step=vel * self.dt,
                             lowpass_hz=float(self.get_parameter("lowpass_hz").value))
        n = len(self.c.joint_names)
        self.q, self.dq = self.c.default_pos.copy(), np.zeros(n)
        self.last_action = np.zeros(n)
        self.ang_vel, self.grav, self.cmd = np.zeros(3), GRAVITY.copy(), np.zeros(3)
        self.front = None
        self.yaw = None
        self.hold = HeadingHold()
        self.was_on = False
        self.t_imu = self.t_joint = 0.0
        self.t_cmd = 0.0
        self.freq_hz = float(self.prior.p["freq_hz"])
        log = str(self.get_parameter("obs_log").value)
        self.log = open(log, "w") if log else None
        self.create_subscription(Imu, "imu", self._imu, 10)
        self.create_subscription(Twist, "cmd_vel", self._cmd, 10)
        self.create_subscription(JointState, "joint_states", self._joints, 10)
        self.create_subscription(Float32MultiArray, "front_scan", self._front, 10)
        self.pub = self.create_publisher(JointState, "joint_targets", 10)
        # the gait clock, for the leg odometry (rsp_odom): which tripod the prior puts on the ground
        self.pub_phase = self.create_publisher(Float32, "gait_phase", 10)
        self.create_timer(self.dt, self._tick)
        self.get_logger().info(f"policy {d}: obs {self.c.obs_dim}, {self.c.rate_hz:.0f} Hz, "
                               f"terms {[t['name'] for t in self.c.terms]}; enabled="
                               f"{self.get_parameter('enabled').value}")

    def _imu(self, m: Imu):
        self.ang_vel = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        q = m.orientation
        self.grav = quat_rotate_inverse((q.x, q.y, q.z, q.w), GRAVITY)
        has_q = m.orientation_covariance[0] >= 0 and (q.x, q.y, q.z, q.w) != (0.0, 0.0, 0.0, 0.0)
        self.yaw = yaw_of((q.x, q.y, q.z, q.w)) if has_q else None
        self.t_imu = time.monotonic()

    def _cmd(self, m: Twist):
        self.cmd = np.array([m.linear.x, m.linear.y, m.angular.z])
        self.t_cmd = time.monotonic()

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

    def _restart(self):
        """fresh state each time the runner is switched on: it starts from the default pose (where the page's
        stand ramp leaves the legs), not from the last target of the previous walk (12/13: with two runners
        that take turns, the one switched on would otherwise jump from wherever it stopped)"""
        self.q, self.dq = self.c.default_pos.copy(), np.zeros(len(self.c.joint_names))
        self.last_action[:] = 0.0
        self.obs.reset()
        self.safety.prev = None
        self.prior.phase = 0.0
        self.hold.ref = None

    def _tick(self):
        if not self.get_parameter("enabled").value:
            self.was_on = False
            return
        if not self.was_on:
            self.was_on = True
            self._restart()
        now = time.monotonic()
        stale = (now - self.t_imu > self.get_parameter("input_timeout").value
                 or (self.get_parameter("joint_source").value == "readback"
                     and now - self.t_joint > self.get_parameter("input_timeout").value))
        # a command that stopped arriving is a stop (2026-11-17: the robot walked on at the last
        # speed after the publisher had ended)
        t_out = float(self.get_parameter("cmd_timeout").value)
        old = t_out > 0 and now - self.t_cmd > t_out
        cmd = np.zeros(3) if stale or old else self.cmd
        if self.get_parameter("heading_hold").value and not stale:
            self.hold.k = float(self.get_parameter("heading_k").value)
            self.hold.wz_max = float(self.get_parameter("heading_wz_max").value)
            cmd = self.hold.step(cmd, self.yaw)
        else:
            self.hold.ref = None
        hz = float(self.get_parameter("gait_hz").value)
        self.prior.p["freq_hz"] = hz if hz > 0 else self.freq_hz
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
        k = float(self.get_parameter("residual_scale").value)
        target = self.safety.apply(self.c.default_pos + prior + k * self.c.scale * action, self.dt)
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
