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
"""
from __future__ import annotations

import math
import os
import subprocess

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import LoadMap
from rclpy.duration import Duration
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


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
        ok = sum(r[1] == "succeeded" and (r[3] if self.truth is not None else r[5]) <= 0.15 for r in self.rows)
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
