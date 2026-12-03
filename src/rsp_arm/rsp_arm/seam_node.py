"""ROS 2 node: fillet seam from the arm's depth camera, the tool-to-seam gap, and a pass plan
(board-plan.md 5). The calculations are rsp_arm's numpy modules (seam.py, weld.py, gap.py);
this node only moves messages.

  depth         [/depth_cam/depth/image_raw] sensor_msgs/Image 16UC1 [mm] or 32FC1 [m]
  camera_info   [/depth_cam/depth/camera_info]
  joint_states  [/controller_manager/joint_states] joint1..joint5 (commanded angles)

  ~/look    (std_srvs/Trigger)  arm to a pose whose camera sees `expected` from >= 0.31 m
                                (weld.view_pose within the servos' limits) -> `goal_joints`
  ~/detect  (std_srvs/Trigger)  seam from the latest depth frame -> base_link; the arm must be
                                still (the camera pose comes from the joint angles and the URDF)
  ~/plan    (std_srvs/Trigger)  one pass along the last seam -> `planned` (preview only)
  ~/execute (std_srvs/Trigger)  the last plan -> `trajectory` (arm_node plays it; the servos only
                                move if the arm's servo bridge is armed)

  seam_marker  visualization_msgs/Marker in base_link
  gap          geometry_msgs/Vector3Stamped, 10 Hz once a seam is known: x = along the seam from
               its end a, y = side (across), z = standoff (out of the corner along the bisector) [m],
               of the tool tip from forward kinematics (gap.py: this is the arm model's estimate)

Where things are: camera = the URDF's depth_cam_frame (optical: x right, y down, z forward) at the
commanded joint1..4; tool tip = end_effector_link + `tool` [x, y, z in link5, m]. The end
effector is not chosen yet: `tool` is a parameter.

Parameters: urdf, servo_map [servos_arm.yaml: joint limits the servos really have], tool [0, 0, 0], work_height [nan = unknown: seam z in base_link], height_tol
[0.025], expected [x, y, z or empty], expected_radius [0.10], stride [2], z_max [1.0],
standoff [0.003], speed [0.010], rate [20].
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, Vector3Stamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker

from .gap import pose, seam_gap
from .kinematics import ARM_JOINTS, Arm
from .seam import depth_to_points, detect_fillet
from .weld import WeldParams, plan_weld, view_pose


def depth_image(m: Image) -> np.ndarray:
    """sensor_msgs/Image -> metres (H, W); 0 / nan = no value."""
    if m.encoding in ("16UC1", "mono16"):
        a = np.frombuffer(bytes(m.data), dtype=">u2" if m.is_bigendian else "<u2")
        a = a.reshape(m.height, m.step // 2)[:, :m.width].astype(np.float64) / 1000.0
    elif m.encoding == "32FC1":
        a = np.frombuffer(bytes(m.data), dtype=">f4" if m.is_bigendian else "<f4")
        a = a.reshape(m.height, m.step // 4)[:, :m.width].astype(np.float64)
    else:
        raise ValueError(f"depth encoding {m.encoding} not handled")
    return a


class SeamNode(Node):
    def __init__(self):
        super().__init__("seam")
        p = self.declare_parameter
        p("urdf", "")
        p("servo_map", "")
        p("tool", [0.0, 0.0, 0.0])
        p("work_height", math.nan)
        p("height_tol", 0.025)
        p("expected", [0.0])
        p("expected_radius", 0.10)
        p("stride", 2)
        p("z_max", 1.0)
        p("standoff", 0.003)
        p("speed", 0.010)
        p("rate", 20.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if not g("urdf"):
            raise RuntimeError("parameter urdf (rsp_description/urdf/rospider.urdf) is required")
        tool = [float(v) for v in g("tool")]
        self.cam = Arm(g("urdf"), tip="depth_cam_frame")
        self.tool = Arm(g("urdf"), tool=tuple(tool) if any(tool) else 0.0)
        if g("servo_map"):
            self.cam.clamp_to_servos(g("servo_map"))
            self.tool.clamp_to_servos(g("servo_map"))
        else:
            self.get_logger().warn("no servo_map: planning within the URDF limits, wider than some arm servos go")
        self.depth, self.K, self.q, self.seam, self.plan = None, None, None, None, None
        self.create_subscription(Image, "depth", lambda m: setattr(self, "depth", m), 2)
        self.create_subscription(CameraInfo, "camera_info", self._info, 2)
        self.create_subscription(JointState, "joint_states", self._state, 10)
        self.pub_marker = self.create_publisher(Marker, "seam_marker", 2)
        self.pub_gap = self.create_publisher(Vector3Stamped, "gap", 10)
        self.pub_planned = self.create_publisher(JointTrajectory, "planned", 2)
        self.pub_traj = self.create_publisher(JointTrajectory, "trajectory", 2)
        self.pub_goal = self.create_publisher(JointState, "goal_joints", 2)
        self.create_service(Trigger, "~/look", self._look)
        self.create_service(Trigger, "~/detect", self._detect)
        self.create_service(Trigger, "~/plan", self._plan)
        self.create_service(Trigger, "~/execute", self._execute)
        self.create_timer(0.1, self._gap)

    def _info(self, m: CameraInfo):
        self.K = np.array(m.k, float).reshape(3, 3)

    def _state(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in ARM_JOINTS):
            self.q = np.array([m.position[idx[n]] for n in ARM_JOINTS])

    def _look(self, req, res):
        exp = [float(v) for v in self.get_parameter("expected").value]
        if len(exp) != 3:
            res.success, res.message = False, "parameter expected [x, y, z] (base_link) is not set"
            return res
        v = view_pose(self.cam, np.array(exp))
        if v is None:
            res.success, res.message = False, "no arm pose sees that point from 0.31 m or more"
            return res
        q, miss, dist = v
        m = JointState()
        m.name, m.position = list(ARM_JOINTS), [float(x) for x in q] + [0.0]
        self.pub_goal.publish(m)
        res.success = True
        res.message = f"looking from {dist:.3f} m (axis {miss * 1e3:.0f} mm off): {np.round(q, 3).tolist()}"
        return res

    def _detect(self, req, res):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if self.depth is None or self.K is None or self.q is None:
            res.success, res.message = False, "waiting for depth, camera_info and joint_states (joint1..5)"
            return res
        D = depth_image(self.depth)
        Tc = pose(self.cam, self.q[:4])
        P = depth_to_points(D, self.K, stride=int(g("stride")), z_max=float(g("z_max")))
        P = P @ Tc[:3, :3].T + Tc[:3, 3]
        exp = [float(v) for v in g("expected")]
        expected = (np.array(exp), float(g("expected_radius"))) if len(exp) == 3 else None
        h, tol = float(g("work_height")), float(g("height_tol"))
        accept = None if math.isnan(h) else (lambda pt, d: abs(pt[2] - h) < tol and abs(d[2]) < 0.3)
        why = []
        seam = detect_fillet(P, view=Tc[:3, 3], why=why, expected=expected, accept=accept)
        if seam is None:
            res.success, res.message = False, f"no fillet seam: {'; '.join(why) or 'no reason given'} ({len(P)} points)"
            return res
        self.seam, self.plan = seam, None
        self._marker()
        mid = 0.5 * (seam.a + seam.b)
        res.success = True
        res.message = (f"seam {seam.length * 1e3:.0f} mm, middle ({mid[0]:.3f}, {mid[1]:.3f}, {mid[2]:.3f}) m in "
                       f"base_link, faces {seam.angle_deg:.0f} deg apart, plane rms {seam.rms * 1e3:.1f} mm, "
                       f"{seam.n_support} points on the weaker face")
        self.get_logger().info(res.message)
        return res

    def _plan(self, req, res):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if self.seam is None:
            res.success, res.message = False, "no seam: call ~/detect first"
            return res
        rate = float(g("rate"))
        plan = plan_weld(self.tool, self.seam, WeldParams(speed=float(g("speed")), standoff=float(g("standoff")),
                                                         rate=rate), q_start=self.q)
        if not plan.ok:
            self.plan = None
            res.success, res.message = False, f"not reachable: {plan.reason} (best try {100 * plan.reach:.0f} %)"
            return res
        tr = JointTrajectory()
        tr.joint_names = list(ARM_JOINTS)
        for i, q in enumerate(plan.Q):
            t = i / rate
            tr.points.append(JointTrajectoryPoint(positions=[float(v) for v in q],
                                                  time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
        self.plan = tr
        self.pub_planned.publish(tr)
        res.success = True
        res.message = (f"pass planned: {len(plan.Q)} targets, {len(plan.Q) / rate:.1f} s, tool pitch "
                       f"{math.degrees(plan.pitch):.0f} deg (wanted {math.degrees(plan.pitch_wanted):.0f})"
                       f"{', reversed' if plan.reversed else ''}")
        return res

    def _execute(self, req, res):
        if self.plan is None:
            res.success, res.message = False, "no plan: call ~/plan first"
            return res
        self.pub_traj.publish(self.plan)
        res.success, res.message = True, "sent to the arm"
        return res

    def _marker(self):
        m = Marker()
        m.header.frame_id, m.header.stamp = "base_link", self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "seam", 0, Marker.LINE_STRIP, Marker.ADD
        m.scale.x = 0.003
        m.color.r, m.color.g, m.color.a = 1.0, 0.3, 1.0
        m.pose.orientation.w = 1.0
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in (self.seam.a, self.seam.b)]
        self.pub_marker.publish(m)

    def _gap(self):
        if self.seam is None or self.q is None:
            return
        g = seam_gap(self.seam, pose(self.tool, self.q)[:3, 3])
        m = Vector3Stamped()
        m.header.frame_id, m.header.stamp = "seam", self.get_clock().now().to_msg()
        m.vector.x, m.vector.y, m.vector.z = g.along, g.side, g.standoff
        self.pub_gap.publish(m)


def main():
    rclpy.init()
    node = SeamNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
