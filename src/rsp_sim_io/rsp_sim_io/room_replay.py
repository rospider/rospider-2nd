"""ROS 2 node: replays a simulator recording of a walk around a room as the robot's sensor topics.

The recording comes from rl/scripts/record_room.py (Isaac, one robot walking a loop with a flat
policy). This node publishes it in real time under our topic names, so that the scan levelling,
the leg odometry, the EKF and a SLAM node can be tried on the simulated gait without a live
link to the simulator. It also writes down how well the stack localised.

  outputs  scan_raw (sensor_msgs/LaserScan, frame lidar_frame, every `scan_every` ticks; all beams
           carry the same time, the recording has no lidar rotation)
           imu (sensor_msgs/Imu in base_link: orientation and angular velocity, at the policy rate)
           joint_states (the joint targets sent, as the vendor driver reports; `joints: true` =
           the true angles), gait_phase (std_msgs/Float32), cmd_vel (geometry_msgs/Twist)
           truth (nav_msgs/Odometry, frame `truth`: the simulator's pose; no TF)
           TF base_link -> lidar_frame (static)
           with `odom: truth`: TF odom -> base_footprint -> base_link from the true pose, for a
           run that takes the leg odometry and the EKF out of the question
  inputs   TF map -> base_footprint and odom -> base_footprint (what the stack estimated), map
  written  `out`.csv: per 5 ticks t, the true x y yaw, the map and the odom estimate of them
           `out`_map.npz: the last occupancy grid

Parameters: file (.npz), odom [legs | truth], joints [sent | true], scan_every [2], out,
start_delay [3.0 s], settle [5.0 s after the last tick before the files are written].
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import Float32
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class RoomReplay(Node):
    def __init__(self):
        super().__init__("room_replay")
        p = self.declare_parameter
        p("file", "")
        p("odom", "legs")
        p("joints", "sent")
        p("scan_every", 2)
        p("out", "/tmp/room_replay")
        p("start_delay", 3.0)
        p("settle", 5.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        d = np.load(g("file"))
        self.d = {k: d[k] for k in d.files}
        self.dt = float(d["dt"])
        self.n = len(d["yaw"])
        self.names = [str(s) for s in d["joint_names"]]
        self.joint = d["joint_pos"] if g("joints") == "true" else d["joint_sent"]
        self.truth_odom = g("odom") == "truth"
        self.every = int(g("scan_every"))
        self.out = g("out")
        self.k = -int(float(g("start_delay")) / self.dt)
        self.after = int(float(g("settle")) / self.dt)
        self.rows = []
        self.map = None
        self.pub_scan = self.create_publisher(LaserScan, "scan_raw", 10)
        self.pub_imu = self.create_publisher(Imu, "imu", 50)
        self.pub_joint = self.create_publisher(JointState, "joint_states", 20)
        self.pub_phase = self.create_publisher(Float32, "gait_phase", 20)
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.pub_truth = self.create_publisher(Odometry, "truth", 10)
        self.tf_buf = Buffer()
        self.tf_listen = TransformListener(self.tf_buf, self)
        self.tf_out = TransformBroadcaster(self)
        self.tf_static = StaticTransformBroadcaster(self)
        s = TransformStamped()
        s.header.stamp = self.get_clock().now().to_msg()
        s.header.frame_id, s.child_frame_id = "base_link", "lidar_frame"
        s.transform.translation.x, s.transform.translation.y, s.transform.translation.z = (float(v) for v in d["lidar_pos"])
        s.transform.rotation.w = 1.0
        self.tf_static.sendTransform(s)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "/map", self._map, latched)
        self.stamps = {}
        self.create_timer(self.dt, self._tick)
        self.get_logger().info(f"room replay: {self.n} ticks at {1 / self.dt:.2f} Hz ({self.n * self.dt:.0f} s), odom from {g('odom')}")

    def _map(self, m: OccupancyGrid):
        self.map = m

    def _tick(self):
        k = self.k
        self.k += 1
        if k < 0:
            return
        if k >= self.n:
            if k == self.n + self.after:
                self._finish()
            return
        d = self.d
        now = self.get_clock().now()
        stamp = now.to_msg()
        self.stamps[k] = now
        w, x, y, z = (float(v) for v in d["quat_w"][k])
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = stamp, "base_link"
        imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z = w, x, y, z
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (float(v) for v in d["gyro_b"][k])
        self.pub_imu.publish(imu)
        js = JointState()
        js.header.stamp, js.name, js.position = stamp, self.names, [float(v) for v in self.joint[k]]
        self.pub_joint.publish(js)
        self.pub_phase.publish(Float32(data=float(np.ravel(d["phase"][k])[0])))
        c = Twist()
        c.linear.x, c.linear.y, c.angular.z = (float(v) for v in d["cmd"][k])
        self.pub_cmd.publish(c)
        px, py, pz = (float(v) for v in d["pos"][k])
        yaw = float(d["yaw"][k])
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, "truth", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = px, py, pz
        o.pose.pose.orientation.w, o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z = w, x, y, z
        self.pub_truth.publish(o)
        if self.truth_odom:
            a = TransformStamped()
            a.header.stamp, a.header.frame_id, a.child_frame_id = stamp, "odom", "base_footprint"
            a.transform.translation.x, a.transform.translation.y = px, py
            a.transform.rotation.z, a.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            b = TransformStamped()
            b.header.stamp, b.header.frame_id, b.child_frame_id = stamp, "base_footprint", "base_link"
            b.transform.translation.z = pz
            # base_link in the levelled, yawed frame: the orientation with the yaw taken out
            cz, sz = math.cos(-yaw / 2), math.sin(-yaw / 2)
            b.transform.rotation.w = cz * w - sz * z
            b.transform.rotation.x = cz * x - sz * y
            b.transform.rotation.y = cz * y + sz * x
            b.transform.rotation.z = cz * z + sz * w
            self.tf_out.sendTransform([a, b])
        if k % self.every == 0:
            r = d["ranges"][k]
            s = LaserScan()
            s.header.stamp, s.header.frame_id = stamp, "lidar_frame"
            n = len(r)
            s.angle_min, s.angle_increment = 0.0, 2 * math.pi / n
            s.angle_max = s.angle_increment * (n - 1)
            s.time_increment, s.scan_time = 0.0, self.dt * self.every
            s.range_min, s.range_max = 0.02, float(d["lidar_range"])
            s.ranges = [float(v) for v in r]
            self.pub_scan.publish(s)
        if k % 5 == 0 and k >= 10:
            j = k - 10                       # a tick old enough for its transforms to have arrived
            row = [j * self.dt, float(d["pos"][j][0]), float(d["pos"][j][1]), float(d["yaw"][j])]
            for parent in ("map", "odom"):
                try:
                    t = self.tf_buf.lookup_transform(parent, "base_footprint", self.stamps[j]).transform
                    row += [t.translation.x, t.translation.y, _yaw(t.rotation)]
                except Exception:  # noqa: BLE001  not there (yet)
                    row += [math.nan] * 3
            self.rows.append(row)
            self.stamps = {i: v for i, v in self.stamps.items() if i > j}

    def _finish(self):
        np.savetxt(self.out + ".csv", np.array(self.rows), delimiter=",",
                   header="t,true_x,true_y,true_yaw,map_x,map_y,map_yaw,odom_x,odom_y,odom_yaw", comments="")
        if self.map is not None:
            i = self.map.info
            np.savez_compressed(self.out + "_map.npz", data=np.array(self.map.data, dtype=np.int8).reshape(i.height, i.width),
                                resolution=i.resolution, origin=np.array([i.origin.position.x, i.origin.position.y]))
        self.get_logger().info(f"room replay: wrote {self.out}.csv ({len(self.rows)} rows), map {'saved' if self.map is not None else 'never received'}")
        raise SystemExit


def main():
    rclpy.init()
    node = RoomReplay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
