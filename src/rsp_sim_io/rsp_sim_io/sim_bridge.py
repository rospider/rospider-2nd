"""ROS 2 node: the ROS end of the live link to the simulator (rl/scripts/sim_live.py,
docs/design/nav-plan.md). The simulator runs in real time in the Isaac container and sends one
UDP packet per policy tick; this node publishes it as the robot's sensor topics and sends the
velocity command back. Topics are the ones of room_replay, so the same stack runs on both.

  outputs  scan_raw (sensor_msgs/LaserScan, frame lidar_frame; one per lidar turn the simulator sends,
           every `scan_every`-th; stamped with the time of its last beam, time_increment between beams)
           imu (sensor_msgs/Imu in base_link; every sample of the tick, each with its own time), joint_states (the joint targets sent; `joints: true`
           = the true angles; effort = the simulator's joint torque [N m] of the tick before, RSPT), gait_phase (std_msgs/Float32)
           cmd_vel (geometry_msgs/Twist): the command the simulator applied in that tick
           truth (nav_msgs/Odometry, frame `truth`: position relative to the simulator's env
           origin; no TF), TF base_link -> lidar_frame (static)
  arm      (the site model, site-plan.md S4) arm_joint_states (sensor_msgs/JointState joint1..5, the
           simulated arm's angles, every tick); arm_targets_topic [arm/joint_targets] (the arm node's
           targets) is sent on to the simulator as it comes
  weld     (site-plan.md S6) weld/arc and leg_hold (std_msgs/Bool) are sent to the simulator (RSPW, one
           byte: bit 0 arc, bit 1 legs hold the stance) when they change and every 0.5 s
  input    `cmd_topic` [/cmd_vel] (geometry_msgs/Twist), limited to `limits` and sent on at 20 Hz.
           A command older than `cmd_timeout` [0.5 s] is sent as zero.
  on exit  sends the stop flag: the simulator writes its files and ends (`stop_sim: true`).

Parameters: port_in [47001], port_out [47002], scan_every [1], joints [sent | true],
limits [vx min, vx max, |vy|, |wz|] = [-0.10, 0.18, 0.08, 0.5], dead [0.02, 0.05]: a command
smaller than this in m/s and rad/s is sent as zero (the policy was not evaluated below 0.05 m/s).
/clock (rosgraph_msgs/Clock) at 200 Hz: simulator time + 100 s, advanced between ticks by the wall
clock but never past the end of the next tick. Run every other node with use_sim_time: true;
this node itself keeps the wall clock.
"""
from __future__ import annotations

import json
import socket
import struct
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.clock import ClockType
from rclpy.duration import Duration
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import Bool, Float32
from tf2_ros import StaticTransformBroadcaster


T0 = 100.0        # simulator time 0 on the ROS clock [s]: some nodes treat time 0 as "no time"


class SimBridge(Node):
    def __init__(self):
        super().__init__("sim_bridge")
        p = self.declare_parameter
        p("port_in", 47001)
        p("port_out", 47002)
        p("scan_every", 1)
        p("joints", "sent")
        p("cmd_topic", "/cmd_vel")
        p("cmd_timeout", 0.5)
        p("limits", [-0.10, 0.18, 0.08, 0.5])
        p("dead", [0.02, 0.05])
        p("stop_sim", True)
        p("arm_targets_topic", "arm/joint_targets")
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.rx.bind(("127.0.0.1", int(g("port_in"))))
        self.rx.setblocking(False)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.dest = ("127.0.0.1", int(g("port_out")))
        self.every, self.true_joints = int(g("scan_every")), g("joints") == "true"
        self.limits, self.dead, self.timeout = list(g("limits")), list(g("dead")), float(g("cmd_timeout"))
        self.stop_sim = bool(g("stop_sim"))
        self.info, self.effort = None, None
        self.cmd, self.cmd_time = (0.0, 0.0, 0.0), None
        self.ticks, self.last_tick, self.lost = 0, None, 0
        self.t_tick, self.scans = None, 0
        self.wall_tick = None
        self.pub_scan = self.create_publisher(LaserScan, "scan_raw", 10)
        self.pub_imu = self.create_publisher(Imu, "imu", 50)
        self.pub_joint = self.create_publisher(JointState, "joint_states", 20)
        self.pub_phase = self.create_publisher(Float32, "gait_phase", 20)
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.pub_truth = self.create_publisher(Odometry, "truth", 10)
        self.tf_static = StaticTransformBroadcaster(self)
        self.create_subscription(Twist, g("cmd_topic"), self._cmd, 10)
        self.pub_arm = self.create_publisher(JointState, "arm_joint_states", 20)
        self.create_subscription(JointState, g("arm_targets_topic"), self._arm_targets, 10)
        self.weld_flags = 0
        self.create_subscription(Bool, "weld/arc", lambda m: self._weld_flag(1, m.data), 10)
        self.create_subscription(Bool, "leg_hold", lambda m: self._weld_flag(2, m.data), 10)
        self.create_timer(0.5, self._send_weld)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.create_timer(0.005, self._receive)
        self.create_timer(0.05, self._send)
        self.create_timer(10.0, self._report)
        self.get_logger().info(f"sim bridge: waiting for the simulator on UDP {g('port_in')}")

    def _cmd(self, m: Twist):
        lo, hi, vy, wz = self.limits
        v = (min(max(m.linear.x, lo), hi), min(max(m.linear.y, -vy), vy), min(max(m.angular.z, -wz), wz))
        if abs(v[0]) < self.dead[0] and abs(v[1]) < self.dead[0] and abs(v[2]) < self.dead[1]:
            v = (0.0, 0.0, 0.0)
        self.cmd, self.cmd_time = v, time.monotonic()

    def _arm_targets(self, m: JointState):
        names = (self.info or {}).get("arm_names") or []
        if not names:
            return
        given = dict(zip(m.name, m.position))
        if not all(n in given for n in names):
            return
        self.tx.sendto(b"RSPA" + struct.pack(f"<{len(names)}f", *(float(given[n]) for n in names)), self.dest)

    def _weld_flag(self, bit: int, on: bool):
        new = (self.weld_flags | bit) if on else (self.weld_flags & ~bit)
        if new != self.weld_flags:
            self.weld_flags = new
            self._send_weld()

    def _send_weld(self):
        self.tx.sendto(b"RSPW" + bytes([self.weld_flags]), self.dest)

    def _send(self, flag: int = 0):
        v = self.cmd
        if self.cmd_time is None or time.monotonic() - self.cmd_time > self.timeout:
            v = (0.0, 0.0, 0.0)
        self.tx.sendto(b"RSPC" + struct.pack("<3fB", *v, flag), self.dest)

    def _send_clock(self):
        if self.t_tick is None:
            return
        ahead = min(time.monotonic() - self.wall_tick, float(self.info["dt"]))
        self.pub_clock.publish(Clock(clock=(self.t_tick + Duration(nanoseconds=int(ahead * 1e9))).to_msg()))

    def _report(self):
        if self.ticks:
            self.get_logger().info(f"sim bridge: {self.ticks} ticks received, {self.lost} lost")

    def _receive(self):
        while True:
            try:
                data = self.rx.recv(65535)
            except BlockingIOError:
                self._send_clock()
                return
            if data[:4] == b"RSPH":
                if self.info is None:
                    self.info = json.loads(data[4:].decode())
                    s = TransformStamped()
                    s.header.stamp = Time(nanoseconds=int(T0 * 1e9)).to_msg()
                    s.header.frame_id, s.child_frame_id = "base_link", "lidar_frame"
                    t = s.transform.translation
                    t.x, t.y, t.z = (float(v) for v in self.info["lidar_pos"])
                    s.transform.rotation.w = 1.0
                    self.tf_static.sendTransform(s)
                    self.get_logger().info(f"sim bridge: simulator {self.info['task']} {self.info['ckpt']}, "
                                           f"{1 / self.info['dt']:.2f} Hz, {self.info['beams']} beams")
            elif data[:4] == b"RSP1" and self.info is not None:
                self._tick(data)
            elif data[:4] == b"RSPS" and self.info is not None and self.t_tick is not None:
                self._scan(data)
            elif data[:4] == b"RSPJ" and self.info is not None and self.info.get("arm_names"):
                k, t_sim = struct.unpack("<Id", data[4:16])
                js = JointState()
                js.header.stamp = Time(seconds=T0 + t_sim + float(self.info["dt"])).to_msg()   # the tick's end, as RSP1 and the camera
                js.name = list(self.info["arm_names"])
                js.position = [float(q) for q in np.frombuffer(data[16:], dtype=np.float32)]
                n, na = len(self.info["joint_names"]), len(js.name)
                if self.effort is not None and len(self.effort) >= n + na:
                    js.effort = [float(q) for q in self.effort[n:n + na]]
                self.pub_arm.publish(js)
            elif data[:4] == b"RSPT":                 # joint torques (legs, then arm), for the dashboard
                self.effort = np.frombuffer(data[16:], dtype=np.float32)

    def _stamp(self, age: float):
        return (self.t_tick - Duration(nanoseconds=int(max(age, 0.0) * 1e9))).to_msg()

    def _tick(self, data: bytes):
        k, _t = struct.unpack("<Id", data[4:16])
        v = np.frombuffer(data[16:], dtype=np.float32)
        n = len(self.info["joint_names"])
        sent, true = v[:n], v[n:2 * n]
        i = 2 * n
        phase, cmd, pos, yaw = v[i], v[i + 1:i + 4], v[i + 4:i + 7], v[i + 7]
        samples = v[i + 8:].reshape(-1, 8)
        if self.last_tick is not None and k > self.last_tick + 1:
            self.lost += k - self.last_tick - 1
        self.last_tick = k
        self.ticks += 1
        # Stamps are SIMULATOR time (+ T0), and this node publishes /clock: the other nodes run with
        # use_sim_time. Why (11/23): with wall-clock stamps the stack is only right while the simulator
        # keeps real time. With video recording and the rolling lidar it ran about 11 % slow, the EKF
        # integrated the gyro over wall-clock intervals and the heading ran 11 % fast in turns.
        self.t_tick = Time(nanoseconds=int((_t + float(self.info["dt"]) + T0) * 1e9), clock_type=ClockType.ROS_TIME)
        self.wall_tick = time.monotonic()
        stamp = self.t_tick.to_msg()
        w = x = y = z = 0.0
        for smp in samples:                           # oldest first
            w, x, y, z = (float(q) for q in smp[4:8])
            imu = Imu()
            imu.header.stamp, imu.header.frame_id = self._stamp(float(smp[0])), "base_link"
            imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z = w, x, y, z
            imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (float(q) for q in smp[1:4])
            # not zero (an all-zero covariance tells the EKF the orientation is exact): roll and pitch from
            # gravity (0.6 deg), yaw from the filter's integrated gyro (3 deg); gyro 0.001 rad/s (11/17 measurement)
            imu.orientation_covariance = [1e-4, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 2.5e-3]
            imu.angular_velocity_covariance = [1e-6, 0.0, 0.0, 0.0, 1e-6, 0.0, 0.0, 0.0, 1e-6]
            self.pub_imu.publish(imu)
        js = JointState()
        js.header.stamp, js.name = stamp, self.info["joint_names"]
        js.position = [float(q) for q in (true if self.true_joints else sent)]
        if self.effort is not None and len(self.effort) >= n:
            js.effort = [float(q) for q in self.effort[:n]]
        self.pub_joint.publish(js)
        self.pub_phase.publish(Float32(data=float(phase)))
        c = Twist()
        c.linear.x, c.linear.y, c.angular.z = (float(q) for q in cmd)
        self.pub_cmd.publish(c)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, "truth", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = (float(q) for q in pos)
        o.pose.pose.orientation.w, o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z = w, x, y, z
        o.twist.twist.angular.z = float(yaw)          # the true yaw, to spare the reader the quaternion
        self.pub_truth.publish(o)

    def _scan(self, data: bytes):
        age, inc, turn = struct.unpack("<3f", data[4:16])
        ranges = np.frombuffer(data[16:], dtype=np.float32)
        self.scans += 1
        if self.scans % self.every:
            return
        s = LaserScan()
        s.header.stamp, s.header.frame_id = self._stamp(age), "lidar_frame"
        m = len(ranges)
        s.angle_min, s.angle_increment = 0.0, 2 * np.pi / m
        s.angle_max = s.angle_increment * (m - 1)
        s.time_increment, s.scan_time = float(inc), float(turn) * self.every
        s.range_min, s.range_max = 0.02, float(self.info["lidar_range"])
        s.ranges = [float(q) for q in ranges]
        self.pub_scan.publish(s)

    def stop(self):
        if self.stop_sim:
            self.cmd = (0.0, 0.0, 0.0)
            for _ in range(3):
                self._send(flag=1)


def main():
    rclpy.init()
    node = SimBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()
