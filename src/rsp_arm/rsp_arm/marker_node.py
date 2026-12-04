"""ROS 2 node: finds the weld zone's ArUco marker in the arm camera and says where to stand
(docs/design/site-plan.md S4). The same on the robot and in the simulator; no truth.

  image        [depth_cam/rgb/image_raw] sensor_msgs/Image (bgr8), camera_info alongside it
  arm_joints   [arm_joint_states] sensor_msgs/JointState joint1..5: where the arm is (camera pose from
               the URDF, as seam_node: no hand-eye calibration)
  TF           `frame` -> base_link at the image's time
  ->  weld_zone/marker  geometry_msgs/PoseStamped (`frame`): the marker, median of the last `keep` sightings
  ->  weld_zone/stand   geometry_msgs/PoseStamped (`frame`): where base_link should be to work on the seam
  ->  weld_zone/seen    std_msgs/String: "id n spread_mm yaw_spread_deg stamp_s" after each sighting
               (stamp: the image's time, so that a listener can tell sightings from before a reset)
  Sightings are dropped while the body turns (> 1.5 deg in 0.3 s) or moves (> 2 cm), or leans more
  than max_tilt [6 deg] (on the stairs the 2D odometry's pose is not the camera's).
  ~/reset (std_srvs/Trigger): forget the sightings

Parameters: urdf, frame [odom: the sightings are kept there; the leg odometry does not jump the way
AMCL's map -> odom does, and the approach is a short walk], dictionary [4x4_50], zone_id [7], marker_size [0.12 m], stand_offset [sx, sz] in the
marker frame (x right, y up, z towards the viewer; site.py: [-0.42, 0.22]), keep [9], max_range [1.5 m],
max_reproj [2.0 px], rate [5 Hz].
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .kinematics import Arm
from .marker import detect, marker_pose, reprojection_px, stand_pose_2d


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    """(x, y, z, w); the branch on the largest diagonal term (no division by a small w)"""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S, 0.25 * S)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    S = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0.0, 0.0, 0.0]
    q[i], q[j], q[k] = 0.25 * S, (R[j, i] + R[i, j]) / S, (R[k, i] + R[i, k]) / S
    return (q[0], q[1], q[2], (R[k, j] - R[j, k]) / S)


def _T(tf) -> np.ndarray:
    tr, ro = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_R(ro.x, ro.y, ro.z, ro.w), (tr.x, tr.y, tr.z)
    return T


class MarkerNode(Node):
    def __init__(self):
        super().__init__("marker")
        p = self.declare_parameter
        p("urdf", "")
        p("frame", "odom")
        p("dictionary", "4x4_50")
        p("zone_id", 7)
        p("marker_size", 0.12)
        p("stand_offset", [-0.42, 0.22])
        p("keep", 9)
        p("max_range", 1.5)
        p("max_reproj", 2.0)
        p("rate", 5.0)
        p("max_tilt", 6.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.cam = Arm(g("urdf"), tip="depth_cam_frame")
        self.frame = g("frame")
        self.dict, self.zone, self.size = g("dictionary"), int(g("zone_id")), float(g("marker_size"))
        self.offset, self.keep = [float(v) for v in g("stand_offset")], int(g("keep"))
        self.max_range, self.max_reproj, self.period = float(g("max_range")), float(g("max_reproj")), 1.0 / float(g("rate"))
        self.max_tilt = float(g("max_tilt"))
        self.K, self.q, self.last = None, None, 0.0
        self.drops = {"no_info": 0, "no_arm": 0, "none": 0, "pose": 0, "range": 0, "reproj": 0, "tf_late": 0, "no_tf": 0,
                      "moving": 0, "tilted": 0, "ok": 0}
        self.create_timer(10.0, self._report)
        self.seen: list[tuple[np.ndarray, float]] = []   # the marker in `frame`: position, heading of its face
        self.tf = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf, self, spin_thread=True)   # TF keeps coming in while a callback runs
        self.create_subscription(CameraInfo, "depth_cam/rgb/camera_info", self._info, 2)
        self.create_subscription(JointState, "arm_joint_states", self._arm, 10)
        self.create_subscription(Image, "depth_cam/rgb/image_raw", self._image, 2)
        self.pub_marker = self.create_publisher(PoseStamped, "weld_zone/marker", 2)
        self.pub_stand = self.create_publisher(PoseStamped, "weld_zone/stand", 2)
        self.pub_seen = self.create_publisher(String, "weld_zone/seen", 10)
        self.create_service(Trigger, "~/reset", self._reset)

    def _info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def _arm(self, m):
        d = dict(zip(m.name, m.position))
        if all(f"joint{i}" in d for i in range(1, 6)):
            self.q = np.array([d[f"joint{i}"] for i in range(1, 6)])

    def _report(self):
        """what became of the frames in the last 10 s (a frame without the marker is `none`)"""
        if any(self.drops.values()):
            self.get_logger().info("frames: " + ", ".join(f"{k} {v}" for k, v in self.drops.items() if v))
        self.drops = dict.fromkeys(self.drops, 0)

    def _reset(self, req, res):
        self.seen = []
        res.success, res.message = True, "forgot the sightings"
        return res

    def _image(self, m):
        t_now = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t_now - self.last < self.period:
            return
        if self.K is None or self.q is None:
            self.drops["no_info" if self.K is None else "no_arm"] += 1
            return
        self.last = t_now
        if m.encoding not in ("bgr8", "rgb8"):
            self.drops["encoding"] = self.drops.get("encoding", 0) + 1
            return
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3)
        if m.encoding == "rgb8":
            img = img[..., ::-1]
        found = [c for i, c in detect(img, self.dict) if i == self.zone]
        if not found:
            self.drops["none"] += 1
            return
        pose = marker_pose(found[0], self.size, self.K)
        if pose is None:
            self.drops["pose"] += 1
            return
        Rcm, tcm = pose
        if np.linalg.norm(tcm) > self.max_range:
            self.drops["range"] += 1
            return
        if reprojection_px(found[0], self.size, self.K, Rcm, tcm) > self.max_reproj:
            self.drops["reproj"] += 1
            return
        # The body's pose at the image's time; if the odometry has not got there yet, the newest pose
        # when it is at most 0.15 s older. Either way only while the body is still: turning or
        # leaning, the image and the pose disagree by more than the marker is worth (0.4 rad/s x 0.15 s
        # = 3.4 deg, 6 cm at 1 m).
        stamp = Time.from_msg(m.header.stamp)
        try:
            tf = self.tf.lookup_transform(self.frame, "base_link", stamp)
        except TransformException:
            try:
                tf = self.tf.lookup_transform(self.frame, "base_link", Time())
            except TransformException:
                self.drops["no_tf"] += 1
                return
            if abs((stamp - Time.from_msg(tf.header.stamp)).nanoseconds) > 0.15e9:
                self.drops["tf_late"] += 1
                return
        T_f_base = _T(tf)
        try:
            before = _T(self.tf.lookup_transform(self.frame, "base_link", Time.from_msg(tf.header.stamp) - Duration(seconds=0.3)))
        except TransformException:
            self.drops["no_tf"] += 1
            return
        turned = abs(math.atan2(T_f_base[1, 0], T_f_base[0, 0]) - math.atan2(before[1, 0], before[0, 0]))
        turned = min(turned, 2 * math.pi - turned)
        if turned > math.radians(1.5) or np.linalg.norm(T_f_base[:2, 3] - before[:2, 3]) > 0.02:
            self.drops["moving"] = self.drops.get("moving", 0) + 1
            return
        if math.degrees(math.acos(min(1.0, T_f_base[2, 2]))) > self.max_tilt:
            self.drops["tilted"] = self.drops.get("tilted", 0) + 1
            return
        self.drops["ok"] += 1
        pc, Rc = self.cam.fk(self.q)                  # depth_cam_frame in base_link (optical: x right, y down, z ahead)
        T_base_cam = np.eye(4)
        T_base_cam[:3, :3], T_base_cam[:3, 3] = Rc, pc
        T_cam_marker = np.eye(4)
        T_cam_marker[:3, :3], T_cam_marker[:3, 3] = Rcm, tcm
        T = T_f_base @ T_base_cam @ T_cam_marker
        # The sign stands upright: only the heading of its face is kept (its z axis on the floor), and
        # the median of the headings is used, not one sighting's whole rotation (a tilt or an IPPE flip of
        # one sighting would swing the working place 0.47 m away by its full angle).
        yaw_m = math.atan2(T[1, 2], T[0, 2])
        self.seen = (self.seen + [(T[:3, 3].copy(), yaw_m)])[-self.keep:]
        P = np.array([p_ for p_, _ in self.seen])
        Y = np.array([y_ for _, y_ in self.seen])
        Y = Y[0] + np.array([math.atan2(math.sin(y_ - Y[0]), math.cos(y_ - Y[0])) for y_ in Y])
        med, yaw_med = np.median(P, axis=0), float(np.median(Y))
        spread = float(np.max(np.linalg.norm(P - med, axis=1)) * 1000) if len(P) > 1 else 0.0
        yaw_spread = float(np.degrees(np.max(np.abs(Y - yaw_med)))) if len(Y) > 1 else 0.0
        T_med = np.eye(4)
        z = np.array([math.cos(yaw_med), math.sin(yaw_med), 0.0])
        y = np.array([0.0, 0.0, 1.0])
        T_med[:3, 0], T_med[:3, 1], T_med[:3, 2], T_med[:3, 3] = np.cross(y, z), y, z, med
        st_ = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        self.pub_seen.publish(String(data=f"{self.zone} {len(self.seen)} {spread:.0f} {yaw_spread:.1f} {st_:.3f}"))
        hdr = m.header
        hdr.frame_id = self.frame
        mk = PoseStamped(header=hdr)
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = (float(v) for v in T_med[:3, 3])
        qx, qy, qz, qw = R_to_quat(T_med[:3, :3])
        mk.pose.orientation.x, mk.pose.orientation.y, mk.pose.orientation.z, mk.pose.orientation.w = qx, qy, qz, qw
        self.pub_marker.publish(mk)
        x, y_, yaw = stand_pose_2d(T_med, self.offset)
        st = PoseStamped(header=hdr)
        st.pose.position.x, st.pose.position.y = x, y_
        st.pose.orientation.z, st.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub_stand.publish(st)

def main():
    rclpy.init()
    node = MarkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
