"""ROS 2 node: sends the robot to a list of named places with Nav2, one after the other, and
scores every arrival with the simulator's true pose (docs/design/nav-plan.md).

Places are given in ROOM coordinates (config/places_room.yaml). The map frame of slam_toolbox
starts at the robot's first pose, so a place is turned into a map goal with the first true pose:
`start` [x, y, yaw deg in room coordinates], or, with `start_from_truth: true`, the first message
on `truth` (position relative to the simulator's env origin, `truth_offset` added).

  inputs   truth (nav_msgs/Odometry; twist.angular.z carries the true yaw), TF map -> base_footprint
  action   navigate_to_pose (nav2_msgs/NavigateToPose)
  written  `out`_places.csv: per goal the place, result, time, true distance and heading error at the
           end, the same from the map estimate, path walked
           `out`_trace.csv: at 2 Hz t, true x y yaw (room), estimated x y yaw (room), goal index,
           the odometry's x y yaw (odom -> base_footprint, turned into room coordinates as if it were the map)
Ends (SystemExit) after the last place; a launch file can shut everything down on that.

`use_truth: false` is the way of the real robot, which has no true pose: the robot stands on the
place `start_place` when the node starts, and that place is the first pose (and, with a saved
map, the initial pose given to AMCL). `truth`, when it arrives (simulator), is then only written
to the files; one thing still reads it: the simulator puts a fallen robot back on its start, and
that jump ends the run. A fall is otherwise seen by the IMU: tilt above 60 deg for 0.5 s.

Segments in `visit` besides place names:
  stairs:<heading deg>:<distance m>:<speed m/s>[:<map>[:<exit place>]]   walked without Nav2 (nav-plan.md 5.5)
  zone:<place>   a weld zone (site-plan.md S4): stand still while rsp_arm's marker node collects
                 sightings of the zone's ArUco marker (weld_zone/seen, weld_zone/stand in odom), then
                 walk to the working place it gives without Nav2: turn to it, walk straight, turn to
                 its heading. <place> is not used to move, only to score the stop.
  weld:<place>   the weld pass where the robot stands (site-plan.md S6), through rsp_arm's nodes: legs
                 hold the stance (leg_hold), seam/look -> seam/detect -> seam/plan -> seam/execute;
                 the arc (weld/arc) is on while the arm's own estimate (arm/gap, forward kinematics)
                 has the tip on the seam and the arm is moving; then the arm back to `walk` and the
                 legs walk again. <place> only scores.
"""
from __future__ import annotations

import math
import os
import subprocess

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist, Vector3Stamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import LoadMap
from rclpy.duration import Duration
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


ZONE_SEARCH = (0.0, -25.0, -50.0, 25.0, 50.0)   # zone: headings looked at [deg from the arrival] until the marker is seen
STAIRS_AFTER = 0.30      # walked on after the body is level again at the end of a stairs segment [m]


class VisitPlaces(Node):
    def __init__(self):
        super().__init__("visit_places")
        p = self.declare_parameter
        p("places", [""])
        p("visit", [""])
        p("out", "/tmp/visit")
        p("truth_offset", [0.8, 0.8])        # room coordinates of the simulator's env origin (room.START)
        p("warmup", 12.0)                    # s of standing before the first goal: SLAM gets its first scans
        p("goal_timeout", 240.0)
        p("pause", 2.0)
        p("save_map", "")                    # after the last place: save /map here (map_saver_cli) and <this>_origin.txt
        p("map_origin_file", "")             # a saved map: its frame is not this run's first pose but the one in this file
        p("init_error", [0.0, 0.0, 0.0])     # with a saved map: /initialpose = true pose + this [m, m, deg] (room axes)
        p("use_truth", True)                 # false: the first pose is the place `start_place` (real robot)
        p("start_place", "home")
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.places = {}
        for name in g("places"):
            p(name, [0.0, 0.0, 0.0])
            x, y, deg = g(name)
            self.places[name] = (float(x), float(y), math.radians(float(deg)))
        p("visit_list", "")                  # "a,b,c" in place of `visit`
        self.visit = g("visit_list").split(",") if g("visit_list") else list(g("visit"))
        self.out, self.offset = g("out"), list(g("truth_offset"))
        self.use_truth, self.start_place = bool(g("use_truth")), g("start_place")
        self.save_map, self.origin_file, self.init_error = g("save_map"), g("map_origin_file"), list(g("init_error"))
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_hold = self.create_publisher(Bool, "scan_hold", 10)
        self.create_subscription(Imu, "imu", self._imu, 10)
        self.create_timer(0.1, self._stairs)
        p("zone_min_sightings", 5)           # zone: sightings that must agree before walking
        p("zone_max_spread", 0.03)           # m: largest distance of a sighting from their median
        p("zone_speed", 0.08)                # m/s straight to the working place (r1: 0.06..0.22)
        p("zone_stop_lead", 0.02)            # m before the place the walk command stops (the gait coasts)
        p("zone_pos_tol", 0.03)
        p("zone_yaw_tol", 2.0)               # deg
        p("zone_max_yaw_spread", 3.0)        # deg: largest difference of a sighting's heading of the sign from their median
        p("zone_accept", 0.10)               # m: by the odometry, further than this from the place at the end = "stood_off"
        self.zone_seen, self.zone_stand, self.zone = (0, math.inf, math.inf), None, None
        self.create_subscription(String, "weld_zone/seen", self._zone_seen, 10)
        self.create_subscription(PoseStamped, "weld_zone/stand", self._zone_stand, 10)
        self.marker_reset = self.create_client(Trigger, "marker/reset")
        p("zone_clear", 0.20)                # m: the zone walk stops if the levelled scan has anything nearer, +-20 deg ahead
        self.front, self.front_t = math.inf, None
        self.create_subscription(LaserScan, "scan", self._scan, 5)
        self.create_timer(0.1, self._zone_step)
        self.pub_leg_hold = self.create_publisher(Bool, "leg_hold", 10)
        self.pub_arc = self.create_publisher(Bool, "weld/arc", 10)
        self.pub_arm_pose = self.create_publisher(String, "arm/goal_pose", 10)
        self.arm_busy, self.arm_busy_seen, self.gap = False, False, None
        self.create_subscription(Bool, "arm/busy", self._arm_busy, 10)
        self.create_subscription(Vector3Stamped, "arm/gap", self._gap_msg, 10)
        self.gap_t = None
        self.seam_srv = {n: self.create_client(Trigger, f"arm/seam/{n}") for n in ("look", "detect", "plan", "execute")}
        self.weld = None
        self.create_timer(0.1, self._weld_step)
        self.tilt, self.z, self.fell, self.imu_yaw, self.tilt_since = 0.0, 0.0, False, 0.0, None
        self.reloc, self.load_map = None, self.create_client(LoadMap, "/map_server/load_map")
        self.map_dir = os.path.dirname(self.origin_file)
        self.pub_init = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.warmup, self.timeout, self.pause = float(g("warmup")), float(g("goal_timeout")), float(g("pause"))
        self.truth = None                    # x, y, yaw in room coordinates
        self.start = None
        self.tf = Buffer()
        self.tf_listen = TransformListener(self.tf, self)
        self.create_subscription(Odometry, "truth", self._truth, 10)
        self.nav = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.state, self.i, self.t_state = "wait_truth", 0, self.get_clock().now()
        self.t0 = None
        self.goal_handle, self.result_future = None, None
        self.rows, self.trace = [], []
        self.walked, self.last_xy = 0.0, None
        self.create_timer(0.5, self._step)

    # room <-> map: the map frame is the robot's first pose
    def _to_map(self, x, y, yaw):
        sx, sy, syaw = self.start
        dx, dy = x - sx, y - sy
        c, s = math.cos(-syaw), math.sin(-syaw)
        return c * dx - s * dy, s * dx + c * dy, _wrap(yaw - syaw)

    def _to_room(self, x, y, yaw):
        sx, sy, syaw = self.start
        c, s = math.cos(syaw), math.sin(syaw)
        return sx + c * x - s * y, sy + s * x + c * y, _wrap(yaw + syaw)

    def _truth(self, m: Odometry):
        self.truth = (m.pose.pose.position.x + self.offset[0], m.pose.pose.position.y + self.offset[1],
                      m.twist.twist.angular.z)
        self.z = m.pose.pose.position.z
        if self.last_xy is not None and math.hypot(self.truth[0] - self.last_xy[0], self.truth[1] - self.last_xy[1]) > 0.5:
            self.fell = True                 # the simulator put the robot back after a fall
        if self.last_xy is not None:
            self.walked += math.hypot(self.truth[0] - self.last_xy[0], self.truth[1] - self.last_xy[1])
        self.last_xy = self.truth[:2]

    def _tf(self, parent: str, child: str):
        try:
            t = self.tf.lookup_transform(parent, child, Time()).transform
        except Exception:  # noqa: BLE001  not there yet
            return None
        q = t.rotation
        return t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def _raw(self, parent: str = "map"):
        """Pose of base_footprint in `parent`. For the map: the latest map -> odom with the latest
        odom -> base_footprint, as Nav2 uses it (while the scan is held back on stairs, map -> odom
        stops coming and a direct lookup would freeze at its last time)."""
        odom = self._tf("odom", "base_footprint")
        if parent == "odom" or odom is None:
            return odom
        m = self._tf("map", "odom")
        if m is None:
            return None
        c, s_ = math.cos(m[2]), math.sin(m[2])
        return m[0] + c * odom[0] - s_ * odom[1], m[1] + s_ * odom[0] + c * odom[1], _wrap(m[2] + odom[2])

    def _estimate(self, parent: str = "map"):
        raw = self._raw(parent)
        return None if raw is None else self._to_room(*raw)

    def _imu(self, m: Imu):
        q = m.orientation                    # tilt: angle between the body's z axis and up
        self.tilt = math.acos(max(-1.0, min(1.0, 1 - 2 * (q.x * q.x + q.y * q.y))))
        self.imu_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        # fallen: tilted far and staying there. On stairs the body passes 45 deg for a moment while it
        # climbs (three false alarms in runs g6, g7, g10 with "above 45 deg" alone).
        now = self.get_clock().now()
        self.tilt_since = (self.tilt_since or now) if self.tilt > math.radians(60.0) else None
        if self.tilt_since is not None and (now - self.tilt_since).nanoseconds > 0.5e9:
            self.fell = True

    # A stairs segment (final-plan.md 7.3): Nav2 is idle, the scan is held back, the command is
    # "forward at a fixed speed, keep the heading" on the IMU's yaw, until the odometry
    # has gone `dist` and the body has been level for 1 s.
    def _stairs_start(self, name: str, now):
        _, deg, dist, speed = name.split(":")[:4]
        yaw_room = math.radians(float(deg))
        est, odom = self._raw("map"), self._raw("odom")
        # The heading is held on the yaw of the IMU's orientation, not on the odometry's: the EKF is
        # 2D and integrates the gyro's body z rate, which is not the yaw rate while the body is pitched
        # by 20-30 deg. Runs g5-g10: the odometry's yaw ran off by about 15 deg over one flight and the
        # hold command sat at its limit while the true heading was right.
        self.st = {"dist": float(dist), "speed": float(speed), "odom0": odom, "level_since": None,
                   "yaw": self.imu_yaw + _wrap(self._to_map(0.0, 0.0, yaw_room)[2] - est[2])}
        tx, ty, _ = self.truth if self.truth is not None else self._estimate()
        self.places[name] = (tx + float(dist) * math.cos(yaw_room), ty + float(dist) * math.sin(yaw_room), yaw_room)
        self.walk0, self.z0 = self.walked, self.z
        self.pub_hold.publish(Bool(data=True))
        self.get_logger().info(f"goal {self.i + 1}/{len(self.visit)}: {name}, heading error at the start "
                               f"{math.degrees(_wrap(self.st['yaw'] - self.imu_yaw)):+.1f} deg")
        self._go("stairs")

    def _stairs(self):
        if self.state != "stairs":
            return
        st, odom = self.st, self._raw("odom")
        self.pub_hold.publish(Bool(data=True))
        err = _wrap(st["yaw"] - self.imu_yaw)
        if not st.get("aligned"):            # first turn on the spot to the stairs' heading (s2: 14 deg off, fell)
            if abs(err) < math.radians(3.0) or self._secs() > 15.0:
                st["aligned"], st["odom0"] = True, odom
            else:
                cmd = Twist()
                cmd.angular.z = math.copysign(max(0.15, min(0.4, 1.5 * abs(err))), err)
                self.pub_cmd.publish(cmd)
                return
        gone = math.hypot(odom[0] - st["odom0"][0], odom[1] - st["odom0"][1])
        now = self.get_clock().now()
        level = self.tilt < math.radians(8.0)
        st["level_since"] = (st["level_since"] or now) if level else None
        # `dist` is a lower bound that only has to end ON the stairs (the odometry reads short there);
        # the end is "level again for 1 s", and then STAIRS_AFTER m more to get clear of the edge.
        if st.get("level_at") is None and gone >= st["dist"] and level and (now - st["level_since"]).nanoseconds > 1e9:
            st["level_at"] = gone
        done = st.get("level_at") is not None and gone >= st["level_at"] + STAIRS_AFTER
        cmd = Twist()
        if not done and self._secs() < 30.0 + 4.0 * st["dist"] / st["speed"]:
            cmd.linear.x = st["speed"]
            # As in training (heading hold with stiffness 1.0, limit 0.3 rad/s: walk_scratch.py). Tried
            # 11/23: 1.5 / 0.3 fell in 2 of 4 climbs; 0.5 / 0.1 could not hold the heading at all (the
            # first riser turns the robot left by 15-50 deg) and the robot walked 1 m sideways.
            cmd.angular.z = max(-0.3, min(0.3, 1.0 * err))
            self.pub_cmd.publish(cmd)
            return
        self.pub_cmd.publish(cmd)
        self.pub_hold.publish(Bool(data=False))
        self.get_logger().info(f"stairs end: odometry went {gone:.2f} m, height changed {self.z - self.z0:+.3f} m (truth)")
        parts = self.visit[self.i].split(":")
        if done and len(parts) > 4:
            path = os.path.join(self.map_dir, parts[4])
            # the pose given to AMCL in the next map: the place named as the stairs' exit, or, without
            # one, the estimate carried over the stairs by the odometry (needs both maps in one frame)
            self.reloc = {"room": self._estimate(), "exit": parts[5] if len(parts) > 5 else "", "map": path,
                          "future": self.load_map.call_async(LoadMap.Request(map_url=path))}
        self._record("climbed" if done else "timeout")

    # A weld zone segment (site-plan.md S4). The working place comes only from the camera: the marker
    # node's stand pose in odom. r1 walks forward only (0.06..0.22 m/s) and turns on the spot, so the
    # approach is turn - straight - turn, from where the marker was seen (a place behind the stand).
    def _scan(self, m: LaserScan):
        """nearest return within +-20 deg of base_link's x (the lidar frame's turn from TF)"""
        tf = self._tf("base_link", m.header.frame_id)
        off = tf[2] if tf is not None else 0.0
        best = math.inf
        for k, r in enumerate(m.ranges):
            a = _wrap(m.angle_min + k * m.angle_increment + off)
            if abs(a) < math.radians(20.0) and m.range_min < r < m.range_max:
                best = min(best, r)
        self.front, self.front_t = best, self.get_clock().now()

    def _zone_seen(self, m: String):
        # "id n spread_mm yaw_spread_deg stamp": only sightings from images after this look began count
        # (in-flight messages from before the marker node's reset carry the old count)
        f = m.data.split()
        if self.zone is None or len(f) < 5 or float(f[4]) < self.zone.get("t0", math.inf):
            return
        self.zone_seen = (int(f[1]), float(f[2]) / 1000.0, float(f[3]))
        self.zone["last_seen"] = self.get_clock().now()

    def _zone_stand(self, m: PoseStamped):
        if self.zone is None or Time.from_msg(m.header.stamp).nanoseconds * 1e-9 < self.zone.get("t0", math.inf):
            return
        q = m.pose.orientation
        self.zone_stand = (m.header.frame_id, m.pose.position.x, m.pose.position.y, 2 * math.atan2(q.z, q.w))

    def _zone_start(self, name: str):
        self.places[name] = self.places[name.split(":")[1]]
        self.zone_seen, self.zone_stand = (0, math.inf, math.inf), None
        self.zone = {"phase": "reset", "t0": self.get_clock().now().nanoseconds * 1e-9}
        self.zone["reset"] = self.marker_reset.call_async(Trigger.Request()) if self.marker_reset.service_is_ready() else None
        self.walk0 = self.walked
        self.get_logger().info(f"goal {self.i + 1}/{len(self.visit)}: {name}, looking for the zone's marker")
        self.pub_cmd.publish(Twist())
        self._go("zone")

    def _zone_phase(self, phase: str):
        self.zone["phase"], self.zone["t"] = phase, self.get_clock().now()

    def _zone_step(self):
        if self.state != "zone":
            return
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        z, odom, cmd = self.zone, self._raw("odom"), Twist()
        if odom is None:
            self.pub_cmd.publish(cmd)
            return
        ph = z["phase"]
        t_ph = (self.get_clock().now() - z.get("t", self.t_state)).nanoseconds * 1e-9
        if self._secs() > 90.0:
            self.pub_cmd.publish(cmd)
            self._record("timeout")
            return
        if ph == "reset":                     # the marker node forgets older sightings first
            self.pub_cmd.publish(cmd)
            if z["reset"] is None:
                if self._secs() > 10.0:
                    self.get_logger().error("zone: the marker node's reset service is not there")
                    self._record("no_marker_node")
                elif self.marker_reset.service_is_ready():
                    z["reset"] = self.marker_reset.call_async(Trigger.Request())
            elif z["reset"].done():
                z["t0"] = self.get_clock().now().nanoseconds * 1e-9
                self._zone_phase("look")
            return
        if ph == "look":
            n, spread, yaw_spread = self.zone_seen
            # sightings stopped (seen once at the picture's edge while turning): search on
            if n and (self.get_clock().now() - z["last_seen"]).nanoseconds > 4e9 and n < g("zone_min_sightings"):
                n = 0
            # Not seen from here: search, turning on the spot (Nav2 stops within 17 deg of the place's heading
            # and the camera sees +-37 deg; s4_zone1: 13.5 deg off, the marker just outside the picture).
            if "yaw0" not in z:
                z["yaw0"], z["k"], z["t_look"] = odom[2], 0, self.get_clock().now()
            if n == 0:
                k = z["k"]
                aim = z["yaw0"] + math.radians(ZONE_SEARCH[k])
                err = _wrap(aim - odom[2])
                t_look = (self.get_clock().now() - z["t_look"]).nanoseconds * 1e-9
                if abs(err) > math.radians(4.0) and not z.get("there"):
                    cmd.angular.z = math.copysign(max(0.15, min(0.4, 1.5 * abs(err))), err)
                    z["t_look"] = self.get_clock().now()
                else:
                    z["there"] = True
                    if t_look > 3.0 and k + 1 < len(ZONE_SEARCH):
                        z["k"], z["there"] = k + 1, False
                        self.get_logger().info(f"zone: no marker yet, turning to {ZONE_SEARCH[k + 1]:+.0f} deg")
            self.pub_cmd.publish(cmd)
            if (self._secs() > 2.0 and n >= g("zone_min_sightings") and spread <= g("zone_max_spread")
                    and yaw_spread <= g("zone_max_yaw_spread") and self.zone_stand):
                frame, sx, sy, syaw = self.zone_stand
                if frame != "odom":
                    self.get_logger().error(f"zone: the stand pose is in {frame}, not odom")
                    self._record("bad_frame")
                    return
                z["stand"] = (sx, sy, syaw)
                z["d0"] = math.hypot(odom[0] - sx, odom[1] - sy)
                m = self._tf("map", "odom")
                if m is not None:          # for the log only: where the marker put the place on the map
                    c, s_ = math.cos(m[2]), math.sin(m[2])
                    rx, ry, ryaw = self._to_room(m[0] + c * sx - s_ * sy, m[1] + s_ * sx + c * sy, _wrap(m[2] + syaw))
                    z["room"] = (rx, ry, ryaw)
                    self.get_logger().info(f"zone: marker seen {n} times (spread {spread * 1000:.0f} mm); working place "
                                           f"(room) {rx:.3f} {ry:.3f} {math.degrees(ryaw):.1f} deg, "
                                           f"{math.hypot(odom[0] - sx, odom[1] - sy):.2f} m away")
                self._zone_phase("turn_to")
            elif self._secs() > 45.0:
                self._record("no_marker")
            return
        sx, sy, syaw = z["stand"]
        dx, dy = sx - odom[0], sy - odom[1]
        dist = math.hypot(dx, dy)

        def turn(err, lo=0.15):
            cmd.angular.z = math.copysign(max(lo, min(0.4, 1.5 * abs(err))), err)

        if ph == "turn_to":
            err = _wrap(math.atan2(dy, dx) - odom[2])
            if dist < g("zone_pos_tol"):
                self._zone_phase("settle_turn")
            elif abs(err) < math.radians(3.0):
                z["bearing"], z["odom_walk0"] = math.atan2(dy, dx), odom
                self._zone_phase("walk")
            elif t_ph > 15.0:                 # never walks with an unknown heading error
                self.pub_cmd.publish(cmd)
                self.get_logger().error(f"zone: could not turn to the working place ({math.degrees(err):+.0f} deg left)")
                self._record("turn_failed")
                return
            else:
                turn(err)
        elif ph == "walk":
            b = z["bearing"]
            ahead = dx * math.cos(b) + dy * math.sin(b)
            gone = math.hypot(odom[0] - z["odom_walk0"][0], odom[1] - z["odom_walk0"][1])
            # The walk is blind (no scan, no costmap): it may not go further than the distance the marker
            # gave plus 10 cm, nor longer than that distance takes at the walk speed plus 10 s.
            if gone > z["d0"] + 0.10 or t_ph > z["d0"] / g("zone_speed") + 10.0:
                self.pub_cmd.publish(cmd)
                self.get_logger().error(f"zone: walked {gone:.2f} m of {z['d0']:.2f} m without arriving; stopped")
                self._record("overrun")
                return
            fresh = self.front_t is not None and (self.get_clock().now() - self.front_t).nanoseconds < 1e9
            if not fresh or self.front < g("zone_clear"):
                self.pub_cmd.publish(cmd)
                if not fresh:
                    self.get_logger().error("zone: no scan in the last 1 s; stopped")
                    self._record("no_scan")
                    return
                self.pub_cmd.publish(cmd)
                self.get_logger().error(f"zone: something {self.front:.2f} m ahead in the scan; stopped")
                self._record("blocked")
                return
            if ahead <= g("zone_stop_lead"):
                self._zone_phase("settle_turn")
            else:
                cmd.linear.x = g("zone_speed")
                aim = math.atan2(dy, dx) if dist > 0.10 else b      # near the place the bearing to it swings
                cmd.angular.z = max(-0.3, min(0.3, 1.0 * _wrap(aim - odom[2])))
        elif ph == "settle_turn":
            if t_ph > 1.0:
                self._zone_phase("turn_final")
        elif ph == "turn_final":
            err = _wrap(syaw - odom[2])
            if abs(err) < math.radians(g("zone_yaw_tol")) or t_ph > 15.0:
                self._zone_phase("settle_end")
            else:
                turn(err, 0.12)
        elif ph == "settle_end":
            if t_ph > 1.5:
                self.pub_cmd.publish(cmd)
                yaw_err = math.degrees(_wrap(syaw - odom[2]))
                # the gait keeps turning a little after the command stops (s7_full1: 6.3 deg left): turn again
                if abs(yaw_err) > g("zone_yaw_tol") and z.get("turns", 0) < 3:
                    z["turns"] = z.get("turns", 0) + 1
                    self._zone_phase("turn_final")
                    return
                ok = dist <= g("zone_accept") and abs(yaw_err) <= 2 * g("zone_yaw_tol")
                self.get_logger().info(f"zone: stopped {dist * 1000:.0f} mm and {yaw_err:+.1f} deg from the marker's "
                                       f"working place (odometry){'' if ok else ': outside zone_accept'}")
                self._record("stood" if ok else "stood_off")
                return
        self.pub_cmd.publish(cmd)

    # The weld pass (site-plan.md S6).
    def _arm_busy(self, m: Bool):
        self.arm_busy = m.data
        self.arm_busy_seen = self.arm_busy_seen or m.data

    def _gap_msg(self, m: Vector3Stamped):
        self.gap, self.gap_t = (m.vector.x, m.vector.y, m.vector.z), self.get_clock().now()

    def _weld_start(self, name: str):
        self.places[name] = self.places[name.split(":")[1]]
        self.weld = {"phase": "hold", "t": self.get_clock().now(), "future": None, "tries": 0, "log": []}
        self.walk0 = self.walked
        self.pub_cmd.publish(Twist())
        self.pub_leg_hold.publish(Bool(data=True))
        self.get_logger().info(f"goal {self.i + 1}/{len(self.visit)}: {name}, legs hold")
        self._go("weld")

    def _weld_phase(self, phase: str):
        self.weld["phase"], self.weld["t"] = phase, self.get_clock().now()
        self.arm_busy_seen = False

    def _weld_call(self, srv: str) -> bool:
        c = self.seam_srv[srv]
        if not c.service_is_ready():
            return False
        self.weld["future"] = c.call_async(Trigger.Request())
        self.weld["srv"] = srv
        return True

    def _weld_end(self, result: str):
        self.pub_arc.publish(Bool(data=False))
        self.pub_arm_pose.publish(String(data="walk"))
        self.weld["result"] = result
        self._weld_phase("stow")

    def _weld_step(self):
        if self.state != "weld":
            return
        w = self.weld
        t_ph = (self.get_clock().now() - w["t"]).nanoseconds * 1e-9
        self.pub_leg_hold.publish(Bool(data=True))
        ph = w["phase"]
        if w.get("future") is not None:                 # a service call in flight
            if not w["future"].done():
                if t_ph > 20.0:                         # the seam node died or hangs: give the legs back
                    self.get_logger().error(f"weld: seam/{w['srv']} did not answer in 20 s")
                    w["future"] = None
                    self._weld_end(f"no_answer_{w['srv']}")
                return
            r = w["future"].result()
            w["future"] = None
            self.get_logger().info(f"weld: seam/{w['srv']}: {'ok' if r.success else 'FAILED'}: {r.message}")
            w["log"].append(f"{w['srv']}: {r.message}")
            w["ok"] = r.success
            w["t_resp"] = self.get_clock().now()
            if w["srv"] == "detect" and r.success:      # "... ) 149 mm, middle ..." : the arc's upper bound along the seam
                import re
                mm = re.search(r"(\d+) mm, middle", r.message)
                if mm:
                    w["seam_len"] = int(mm.group(1)) / 1000.0
            return
        if ph == "hold":
            if t_ph > 2.0 and self._weld_call("look"):
                self._weld_phase("look")
            elif t_ph > 30.0:
                self._weld_end("no_seam_node")
        elif ph == "look":
            if w.get("ok") is False:
                self._weld_end("no_view")
            elif (self.arm_busy_seen and not self.arm_busy and t_ph > 1.0) or t_ph > 25.0 or (
                    not self.arm_busy_seen and w.get("t_resp") is not None
                    and (self.get_clock().now() - w["t_resp"]).nanoseconds > 4e9):
                self._weld_phase("settle")            # no busy within 4 s of look's answer: the arm was already there
        elif ph == "settle":                            # the camera's next frames from the still arm
            if t_ph > 1.5 and self._weld_call("detect"):
                self._weld_phase("detect")
            elif t_ph > 20.0:
                self._weld_end("no_seam_node")
        elif ph == "detect":
            if w.get("ok"):
                w["ok"] = None
                if not self._weld_call("plan"):
                    self._weld_end("no_seam_node")
                    return
                self._weld_phase("plan")
            elif w.get("ok") is False:
                w["ok"], w["tries"] = None, w["tries"] + 1
                if w["tries"] >= 3:
                    self._weld_end("no_seam")
                else:
                    self._weld_phase("settle")
        elif ph == "plan":
            if w.get("ok"):
                w["ok"] = None
                if not self._weld_call("execute"):
                    self._weld_end("no_seam_node")
                    return
                self._weld_phase("pass")
            elif w.get("ok") is False:
                self._weld_end("not_reachable")
            elif t_ph > 20.0:
                self._weld_end("timeout_plan")
        elif ph == "pass":
            # arc on while the arm moves and its own estimate has the tip on the seam
            # a gap older than 0.5 s counts as none (review 4: a stalled seam node kept the arc on)
            g = self.gap if self.gap_t is not None and (self.get_clock().now() - self.gap_t).nanoseconds < 5e8 else None
            L = self.weld.get("seam_len", math.inf)
            on = (self.arm_busy and g is not None and -0.002 <= g[0] <= L + 0.002 and abs(g[1]) < 0.004 and 0.0 <= g[2] < 0.008)
            self.pub_arc.publish(Bool(data=bool(on)))
            if on and not w.get("arc_t"):
                w["arc_t"] = t_ph
                self.get_logger().info("weld: arc on")
            if (self.arm_busy_seen and not self.arm_busy and t_ph > 2.0) or t_ph > 90.0:
                self.get_logger().info(f"weld: pass done (arc first on at {w.get('arc_t', float('nan')):.1f} s)")
                self._weld_end("welded" if w.get("arc_t") else "no_arc")
        elif ph == "stow":
            if (self.arm_busy_seen and not self.arm_busy and t_ph > 1.0) or (not self.arm_busy_seen and t_ph > 4.0) or t_ph > 20.0:
                self.pub_leg_hold.publish(Bool(data=False))
                self._record(w["result"])               # state -> pause: this timer stops holding

    def _secs(self):
        return (self.get_clock().now() - self.t_state).nanoseconds * 1e-9

    def _go(self, state):
        self.state, self.t_state = state, self.get_clock().now()

    def _step(self):
        now = self.get_clock().now()
        if self.fell and self.state not in ("wait_truth", "warmup"):
            self.get_logger().error(f"FELL during goal {self.i + 1} ({self.visit[min(self.i, len(self.visit) - 1)]}); run ended")
            self.pub_hold.publish(Bool(data=False))
            self._finish()
        if self.start is not None:
            e = self._estimate() or (math.nan,) * 3
            o = self._estimate("odom") or (math.nan,) * 3
            self.trace.append([(now - self.t0).nanoseconds * 1e-9, *(self.truth or (math.nan,) * 3), *e, self.i, *o])
        if self.state == "wait_truth":
            if self.truth is not None or not self.use_truth:
                self.first = self.truth if self.use_truth else self.places[self.start_place]
                self.start, self.t0 = self.first, now
                if self.origin_file:
                    with open(self.origin_file) as f:
                        self.start = tuple(float(v) for v in f.read().split())
                self.get_logger().info(f"start (room): {self.first[0]:.2f} {self.first[1]:.2f} {math.degrees(self.first[2]):.0f} deg; "
                                       f"map origin (room): {self.start[0]:.2f} {self.start[1]:.2f} {math.degrees(self.start[2]):.0f} deg")
                self._go("warmup")
        elif self.state == "warmup":
            if self._secs() > 120.0:         # no map -> base_footprint: something did not start
                self.get_logger().error("no pose estimate after 120 s; giving up")
                self._finish()
            if self.origin_file and self._estimate() is None and self._secs() > 3.0:
                self._initial_pose(now)      # AMCL publishes map -> odom only after it has a first pose
            if self._secs() > self.warmup and self._estimate() is not None and self.nav.wait_for_server(timeout_sec=0.1):
                self._go("send")
        elif self.state == "send":
            if self.i >= len(self.visit):
                self._finish()
            name = self.visit[self.i]
            if name.startswith("stairs:"):   # "stairs:<heading in the room, deg>:<distance m>:<speed m/s>"
                self._stairs_start(name, now)
                return
            if name.startswith("zone:"):
                self._zone_start(name)
                return
            if name.startswith("weld:"):
                self._weld_start(name)
                return
            x, y, yaw = self._to_map(*self.places[name])
            goal = NavigateToPose.Goal()
            ps = PoseStamped()
            ps.header.frame_id, ps.header.stamp = "map", now.to_msg()
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            goal.pose = ps
            self.walk0 = self.walked
            self.get_logger().info(f"goal {self.i + 1}/{len(self.visit)}: {name} -> map {x:+.2f} {y:+.2f} {math.degrees(yaw):+.0f} deg")
            self.send_future = self.nav.send_goal_async(goal)
            self.goal_handle, self.result_future = None, None
            self._go("moving")
        elif self.state == "moving":
            if self.goal_handle is None:
                if self.send_future.done():
                    self.goal_handle = self.send_future.result()
                    if not self.goal_handle.accepted:
                        self._record("rejected")
                        return
                    self.result_future = self.goal_handle.get_result_async()
            elif self.result_future.done():
                status = self.result_future.result().status
                self._record({GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
                              GoalStatus.STATUS_CANCELED: "canceled"}.get(status, f"status{status}"))
                return
            if self._secs() > self.timeout:
                if self.goal_handle is not None:
                    self.goal_handle.cancel_goal_async()
                self._record("timeout")
        elif self.state == "pause":
            if self.reloc is not None:
                self._relocalize(now)
            elif self._secs() > self.pause:
                self._go("send")

    def _initial_pose(self, now, room=None, std_xy=0.3, std_deg=20.0):
        if room is None:                     # at the start: the true pose + init_error
            ex, ey, edeg = self.init_error
            room = (self.first[0] + ex, self.first[1] + ey, self.first[2] + math.radians(edeg))
        x, y, yaw = self._to_map(*room)
        m = PoseWithCovarianceStamped()
        m.header.frame_id, m.header.stamp = "map", now.to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        m.pose.covariance[0] = m.pose.covariance[7] = std_xy ** 2
        m.pose.covariance[35] = math.radians(std_deg) ** 2
        self.pub_init.publish(m)
        self.get_logger().info(f"initial pose given: map {x:+.2f} {y:+.2f} {math.degrees(yaw):+.0f} deg, std {std_xy} m {std_deg} deg")

    # After a stairs segment with a map named ("stairs:...:<map yaml>"): the other level has its
    # own map. Load it, and give AMCL the pose carried over the stairs by the odometry, with a wide
    # spread (the leg odometry read 22 % short on the steps, run s1).
    def _relocalize(self, now):
        r = self.reloc
        if r.get("t") is None:
            if r["future"].done():
                with open(r["map"].replace(".yaml", "_origin.txt")) as f:
                    self.start = tuple(float(v) for v in f.read().split())
                r["t"] = now
                self.get_logger().info(f"map {os.path.basename(r['map'])} loaded (result {r['future'].result().result})")
            return
        if (now - r["t"]).nanoseconds > 1.5e9:
            self._initial_pose(now, self.places[r["exit"]] if r["exit"] else r["room"], 0.5, 20.0)
            self.reloc = None
            self._go("pause")
            self.t_state = now + Duration(seconds=6.0)     # 6 s more standing: AMCL takes its first scans

    def _record(self, result: str):
        name = self.visit[self.i]
        px, py, pyaw = self.places[name]
        tx, ty, tyaw = self.truth or (math.nan,) * 3
        e = self._estimate() or (math.nan,) * 3
        row = [name, result, round(self._secs(), 1),
               round(math.hypot(tx - px, ty - py), 3), round(math.degrees(_wrap(tyaw - pyaw)), 1),
               round(math.hypot(e[0] - px, e[1] - py), 3), round(math.degrees(_wrap(e[2] - pyaw)), 1),
               round(math.hypot(e[0] - tx, e[1] - ty), 3), round(self.walked - self.walk0, 2)]
        self.rows.append(row)
        self.get_logger().info(f"PLACE {name}: {result} in {row[2]} s, true error {row[3]} m {row[4]} deg, "
                               f"estimate vs truth {row[7]} m, walked {row[8]} m")
        self.i += 1
        self._go("pause")

    def _finish(self):
        self.pub_arc.publish(Bool(data=False))          # never leave the arc on or the legs held
        self.pub_leg_hold.publish(Bool(data=False))
        with open(self.out + "_places.csv", "w") as f:
            f.write("place,result,secs,true_err_m,true_yaw_err_deg,est_err_m,est_yaw_err_deg,est_vs_true_m,walked_m\n")
            f.writelines(",".join(str(v) for v in r) + "\n" for r in self.rows)
        with open(self.out + "_trace.csv", "w") as f:
            f.write("t,true_x,true_y,true_yaw,est_x,est_y,est_yaw,goal,odom_x,odom_y,odom_yaw\n")
            f.writelines(",".join(f"{v:.4f}" for v in r) + "\n" for r in self.trace)
        if self.save_map:
            r = subprocess.run(["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", self.save_map, "--ros-args",
                                "-p", "save_map_timeout:=10.0"], capture_output=True, text=True, timeout=60)
            with open(self.save_map + "_origin.txt", "w") as f:
                f.write(" ".join(f"{v:.5f}" for v in self.start))
            self.get_logger().info(f"map saved to {self.save_map} (exit {r.returncode}) {r.stdout[-200:] if r.returncode else ''}")
        ok = sum(r[1] in ("succeeded", "stood", "welded") and (r[3] if self.truth is not None else r[5]) <= 0.15 for r in self.rows)
        n_st = sum(r[0].startswith("stairs:") for r in self.rows)
        self.get_logger().info(f"VISIT_END {ok}/{len(self.rows) - n_st} places reached within 0.15 m ({'truth' if self.truth is not None else 'estimate'}), "
                               f"{sum(r[1] == 'climbed' for r in self.rows)}/{n_st} stairs; wrote {self.out}_places.csv")
        raise SystemExit


def main():
    rclpy.init()
    node = VisitPlaces()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
