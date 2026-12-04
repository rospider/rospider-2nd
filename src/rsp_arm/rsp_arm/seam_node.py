"""ROS 2 node: fillet seam from the arm's depth camera, the tool-to-seam gap, and a pass plan
(board-plan.md 5). The calculations are rsp_arm's numpy modules (seam.py, weld.py, gap.py);
this node only moves messages.

  depth         [/depth_cam/depth/image_raw] sensor_msgs/Image 16UC1 [mm] or 32FC1 [m]
  camera_info   [/depth_cam/depth/camera_info]
  joint_states  [/controller_manager/joint_states] joint1..joint5 (commanded angles)
  joint_now     (arm_node) where the arm should be now; used for the gap while fresh (0.3 s),
                because with arm_node lead_s > 0 the commanded angles run ahead of the arm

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

Detector (site-plan.md S5): `detector` depth (two planes in the depth picture), yolo (the keypoint
model on the colour picture + the depth at and beside its points: seam_yolo.py), or both (yolo used,
the depth seam's distance from it logged). yolo needs `yolo_model` (ONNX), the colour topic `image`
and colour/depth of the same size (one camera, or registered).

Parameters: urdf, servo_map [servos_arm.yaml: joint limits the servos really have], tool [0, 0, 0], work_height [nan = unknown: seam z in base_link], height_tol
[0.025], expected [x, y, z or empty], expected_radius [0.10], stride [2], z_max [1.0],
standoff [0.003], speed [0.010], rate [20].
"""
from __future__ import annotations

import math
import time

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
from .seam_image import fit_line, project, side_correction
from .seam_yolo import seam_from_keypoints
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
        p("detector", "depth")               # depth | yolo | both (yolo used, depth's answer compared in the log)
        p("yolo_model", "")                  # ONNX of the keypoint model (weld_seam_train.py --export)
        p("yolo_conf", 0.5)
        p("allow_bare_tool", False)          # plan with tool [0, 0, 0] (end_effector_link itself)
        p("servo", True)                     # during the pass: the seam seen in the colour picture moves the tip across it
        p("servo_gain", 0.5)
        p("servo_hz", 5.0)
        p("servo_max", 0.010)                # m: the largest total move
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.detector = g("detector")
        self.yolo, self.colour = None, None
        if self.detector in ("yolo", "both"):
            from .seam_yolo import SeamYolo
            self.yolo = SeamYolo(g("yolo_model"), conf=float(g("yolo_conf")))
            self.create_subscription(Image, "image", lambda m: setattr(self, "colour", m), 2)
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
        self.q_now, self.t_now = None, 0.0
        self.create_subscription(Image, "depth", lambda m: setattr(self, "depth", m), 2)
        self.create_subscription(CameraInfo, "camera_info", self._info, 2)
        self.create_subscription(JointState, "joint_states", self._state, 10)
        self.create_subscription(JointState, "joint_now", self._now, 10)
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
        # in-pass correction (sim_weld 8.3, site-plan.md S6): published as tip_offset for arm_node
        self.pub_offset = self.create_publisher(Vector3Stamped, "tip_offset", 10)
        self.corr, self.servo_on, self.servo_stats, self.servo_last = np.zeros(3), False, [0, 0], None
        if self.yolo is not None and bool(g("servo")):
            self.create_timer(1.0 / float(g("servo_hz")), self._servo)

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

    def _now(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in ARM_JOINTS):
            self.q_now, self.t_now = np.array([m.position[idx[n]] for n in ARM_JOINTS]), time.monotonic()

    def _detect(self, req, res):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if self.depth is None or self.K is None or self.q is None:
            res.success, res.message = False, "waiting for depth, camera_info and joint_states (joint1..5)"
            return res
        D = depth_image(self.depth)
        Tc = pose(self.cam, self.q[:4])
        y_seam = None
        if self.yolo is not None:
            y_seam, y_msg = self._detect_yolo(D, Tc)
            if self.detector == "yolo":
                if y_seam is None:
                    res.success, res.message = False, y_msg
                    return res
                return self._accept(y_seam, res, y_msg)
            if y_seam is None:                        # "both": the depth seam alone
                self.get_logger().warn(f"keypoint model: {y_msg}; using the depth seam")
        P = depth_to_points(D, self.K, stride=int(g("stride")), z_max=float(g("z_max")))
        P = P @ Tc[:3, :3].T + Tc[:3, 3]
        exp = [float(v) for v in g("expected")]
        expected = (np.array(exp), float(g("expected_radius"))) if len(exp) == 3 else None
        h, tol = float(g("work_height")), float(g("height_tol"))
        accept = None if math.isnan(h) else (lambda pt, d: abs(pt[2] - h) < tol and abs(d[2]) < 0.3)
        why = []
        seam = detect_fillet(P, view=Tc[:3, 3], why=why, expected=expected, accept=accept)
        if y_seam is not None:                        # "both": the keypoint model's seam, the depth one beside it
            if seam is None:
                return self._accept(y_seam, res, y_msg + f"; depth found none ({'; '.join(why)})")
            d_mid = 0.5 * (seam.a + seam.b) - 0.5 * (y_seam.a + y_seam.b)
            side = float(np.linalg.norm(d_mid - (d_mid @ y_seam.direction) * y_seam.direction))
            ang = math.degrees(math.acos(min(1.0, abs(float(seam.direction @ y_seam.direction)))))
            note = y_msg + f"; depth's seam {1000 * side:.1f} mm and {ang:.1f} deg off it, {1000 * seam.length:.0f} mm long"
            # Where the two agree, the line is the keypoint model's and the ENDS are the depth seam's: the
            # model's outer points fall short of the ends (s6_deck5: 121 of 150 mm), the depth histogram
            # along the corner finds them (149 mm).
            u = y_seam.direction
            c = 0.5 * (y_seam.a + y_seam.b)
            ta, tb = sorted([float((seam.a - c) @ u), float((seam.b - c) @ u)])
            ya, yb = sorted([float((y_seam.a - c) @ u), float((y_seam.b - c) @ u)])
            # ...each end only if it is within 20 mm of the model's (a collinear offcut can lengthen the depth run,
            # an occlusion shorten it)
            if side < 0.003 and ang < 3.0:
                ea = ta if abs(ta - ya) < 0.020 else ya
                eb = tb if abs(tb - yb) < 0.020 else yb
                y_seam.a, y_seam.b = c + ea * u, c + eb * u
                note += f"; ends from depth{'' if (ea, eb) == (ta, tb) else ' (one kept from the model)'}"
            return self._accept(y_seam, res, note)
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

    def _detect_yolo(self, D, Tc):
        if self.colour is None:
            return None, "no colour picture yet (image)"
        m = self.colour
        if m.encoding not in ("bgr8", "rgb8"):
            return None, f"colour encoding {m.encoding} not handled"
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3)
        if m.encoding == "rgb8":
            img = img[..., ::-1]
        if img.shape[:2] != D.shape:
            return None, f"colour {img.shape[1]}x{img.shape[0]} and depth {D.shape[1]}x{D.shape[0]} differ (registration?)"
        if m.header.frame_id != self.depth.header.frame_id:
            # the depth camera's K is used for colour pixels: only right when depth is registered to colour
            return None, f"colour ({m.header.frame_id}) and depth ({self.depth.header.frame_id}) are not one frame: register depth to colour"
        kp = self.yolo(img)
        if kp is None:
            return None, "the keypoint model sees no seam"
        why = []
        seam = seam_from_keypoints(kp.xy, D, self.K, Tc, why=why, kconf=kp.kconf)
        if seam is None:
            return None, f"keypoints ({kp.conf:.2f}) but no seam: {'; '.join(why)}"
        # the same gates as the depth detector: near where the work is expected, at its height if known
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        mid = 0.5 * (seam.a + seam.b)
        exp = [float(v) for v in g("expected")]
        if len(exp) == 3 and np.linalg.norm(mid - np.array(exp)) > float(g("expected_radius")):
            return None, f"yolo seam at {np.round(mid, 3).tolist()}, more than expected_radius from {exp}"
        h = float(g("work_height"))
        if not math.isnan(h) and abs(mid[2] - h) > float(g("height_tol")):
            return None, f"yolo seam at height {mid[2]:.3f}, not the work's {h:.3f}"
        return seam, f"yolo {kp.conf:.2f}"

    def _accept(self, seam, res, note):
        self.seam, self.plan = seam, None
        self._marker()
        mid = 0.5 * (seam.a + seam.b)
        res.success = True
        res.message = (f"seam ({note}) {seam.length * 1e3:.0f} mm, middle ({mid[0]:.3f}, {mid[1]:.3f}, {mid[2]:.3f}) m in "
                       f"base_link, faces {seam.angle_deg:.0f} deg apart")
        self.get_logger().info(res.message)
        return res

    def _plan(self, req, res):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if not any(float(v) for v in g("tool")) and not bool(g("allow_bare_tool")):
            # review 3: with tool [0, 0, 0] the plan puts end_effector_link 3 mm from the seam, and the laser
            # tool (127 mm longer) into the plate
            res.success, res.message = False, "tool is [0, 0, 0]: give the end effector's tip (arm.launch.py tool:=x,y,z)"
            return res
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
        self.corr, self.servo_on, self.servo_stats = np.zeros(3), True, [0, 0]
        self.pub_traj.publish(self.plan)
        res.success, res.message = True, "sent to the arm"
        return res

    def _servo(self):
        """While the tip (where the plan has it now: joint_now) is on the seam: the seam line the model
        sees against the planned seam projected from the planned camera pose; half the difference,
        across the seam in the picture's plane, is added to the tip's offset (seam_image.side_correction).
        It corrects what the arm model and the servos get wrong (gravity sag), not the detection."""
        if not self.servo_on or self.seam is None or self.colour is None or self.K is None:
            return
        if self.q_now is None or time.monotonic() - self.t_now > 0.3:
            if self.servo_stats[0] or self.servo_stats[1]:      # the pass has ended: report once
                self.get_logger().info(f"servo: {self.servo_stats[0]} corrections, {self.servo_stats[1]} pictures without the seam; "
                                       f"last offset {np.round(self.corr * 1000, 2).tolist()} mm")
                self.servo_on = False
            return
        q = self.q_now
        g = seam_gap(self.seam, pose(self.tool, q)[:3, 3])
        if not (0.0 <= g.along <= self.seam.length and abs(g.side) < 0.006 and g.standoff < 0.010):
            return
        m = self.colour
        st = (m.header.stamp.sec, m.header.stamp.nanosec)
        if st == self.servo_last:                       # a frame is used once (the timer runs faster than the camera)
            return
        self.servo_last = st
        if m.encoding not in ("bgr8", "rgb8"):
            return
        if self.depth is None or m.header.frame_id != self.depth.header.frame_id:
            self.servo_stats[1] += 1                    # the depth camera's K on colour pixels: only if registered
            return
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3)
        if m.encoding == "rgb8":
            img = img[..., ::-1]
        kp = self.yolo(img)
        if kp is not None:                              # confident points only, and they must lie on one line
            xy = kp.xy[kp.kconf >= 0.5]
            if len(xy) < 5:
                kp = None
            else:
                p0_, n_ = fit_line(xy)
                if np.abs((xy - p0_) @ n_).max() > 4.0:
                    kp = None
        Tc = pose(self.cam, q[:4])
        ends_c = np.array([Tc[:3, :3].T @ (p_ - Tc[:3, 3]) for p_ in (self.seam.a, self.seam.b)])
        if kp is None or ends_c[:, 2].min() < 0.02:
            self.servo_stats[1] += 1
            return
        K = (self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2])
        tip_c = Tc[:3, :3].T @ (pose(self.tool, q)[:3, 3] - Tc[:3, 3])
        shift = side_correction(fit_line(xy), fit_line(project(K, ends_c)), project(K, tip_c)[0], tip_c[2], K[0], Tc[:3, :3])
        step = float(self.get_parameter("servo_gain").value) * shift
        if np.linalg.norm(step) > 0.002:                # one picture moves the tip at most 2 mm
            step *= 0.002 / np.linalg.norm(step)
        self.corr = self.corr + step
        n = np.linalg.norm(self.corr)
        lim = float(self.get_parameter("servo_max").value)
        if n > lim:
            self.corr *= lim / n
        self.servo_stats[0] += 1
        v = Vector3Stamped()
        v.header.frame_id, v.header.stamp = "base_link", self.get_clock().now().to_msg()
        v.vector.x, v.vector.y, v.vector.z = (float(c) for c in self.corr)
        self.pub_offset.publish(v)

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
        q = self.q_now if self.q_now is not None and time.monotonic() - self.t_now < 0.3 else self.q
        if self.seam is None or q is None:
            return
        # the PLANNED tip against the DETECTED seam (review 4: the correction converges to (actual - detected) -
        # arm error, so adding it here made a right correction read as "off the seam" and the arc flickered,
        # s7_full5). The correction is bounded by servo_max instead.
        g = seam_gap(self.seam, pose(self.tool, q)[:3, 3])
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
