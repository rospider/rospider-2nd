"""ROS 2 node: a control-center web page for ROSpider (12/04, user request). Open http://<robot>:8080.

Shows the battery, a motor map (18 leg servos + 5 arm servos), the arm camera, the levelled lidar scan,
the IMU, which input drives the legs (cmd_gate's `source`), and a log. Drives with W A S D (forward,
back, turn) and Q E (step sideways) while the keys are held, speed 1 2 3; Space brakes; Esc or the
red button is the EMERGENCY STOP. The demo view (12/06; since 12/11 the main page at /, also /demo): the
arm camera full screen with the controls laid over it. The control page above is at /control. Standard library only (http.server), so it runs on the Jetson
without anything to install, and in the simulator the same.

  inputs   battery (sensor_msgs/BatteryState, rsp_sensors battery_adapter), scan (LaserScan),
           imu (Imu), joint_states (JointState; effort = joint torque in the simulator),
           joint_targets (JointState, the policy runner's targets), source (String, cmd_gate),
           image_topic (Image, bgr8/rgb8), depth_topic (Image, 16UC1 mm or 32FC1 m; 12/06: shown colour-coded,
           near = red, with the distance at the picture's centre and the nearest point), optionally the
           vendor servo service (below)
  outputs  cmd_topic [cmd_vel_teleop] (Twist): while the page's keys are held (20 Hz; one zero after
           they are let go, and zero if the page goes quiet for cmd_timeout [0.5 s]). On the robot
           cmd_gate gives it priority over Nav2; in the simulator remap it to /cmd_vel.
           stop (Bool): the emergency stop's latch for cmd_gate (zero goes out until released);
           arm/stop (Bool): the arm drops its motion. While stopped the page cannot drive.

Robot modes (12/06, user request: buttons for 기본자세, 토크 해제, 비상 정지, 평지 보행, 계단 보행), POST /mode
{"do": stand | walk_flat | walk_stairs | walk_gait | torque_off}; the state machine is in _mode_tick:
  stand        legs from where they are (joint_states, or the policy's last targets while walking) to the
               policy's default pose (policy_dir/policy.json default_joint_pos) over stand_s [5 s], smoothstep,
               published on joint_targets (servo_bridge sends them when the legs are armed). From walking it
               first sends zero for settle_s [1 s], then turns the runner off, then moves.
  walk_flat    runner `enabled` true (SetParameters on runner_node [runner]); only from the default pose.
  walk_stairs  the same policy (r1n learned flat and 1-6 cm stairs together, blind) with the lower
               speed limits stairs_limits [-0.05, 0.10, 0.0, 0.30] (to be set on the robot); switching
               between the two while walking only changes the limits.
  walk_gait    (12/13, user: a button for the new gait) the second runner gait_runner_node [""; board.launch.py
               sets runner_gait when gait_policy_dir is given]: the v5 policy's tripod prior alone (residual_scale 0,
               docs/design/final-plan.md 8.26: the steadiest on flat ground; not for stairs), speed limits
               gait_limits [-0.10, 0.15, 0.08, 0.4] (the range it was measured at). Only from the default pose; it
               is a different runner, so the page goes through 기본자세 to switch between it and walk_flat/stairs.
               Both policies have the same default pose (checked 12/13).
  arm          (12/13, user: "보행 할때는 로봇팔 보행 자세로") if arm_pose ["": off] is given (joint1..5 [rad],
               comma separated; board.launch.py: walking pose 2, hardware.yaml arm_walk2_pulses), every stand ramp also
               moves the arm from its angles (arm_states) to that pose over the same stand_s, published on
               arm_pose_topic for a servo bridge with the arm's servo table. The servos then hold it while walking.
               No arm angles yet: the legs stand and the arm is left alone (noted on the page).
  torque_off   torque_topic [/rsp/hw/torque] false: all servos limp (our board driver, hw:=rsp only);
               refused while walking.
The emergency stop does not change the mode (the legs keep standing under the policy, command zero).

The emergency stop keeps the servos powered and the legs standing (cmd zero): cutting the torque of a
walking robot drops it. It is a software stop: the robot's own power switch stays the last resort.

Motor map on the robot with OUR board driver rsp_hw (12/06): servo temperature and voltage from its
/diagnostics (it reads one servo every 0.5 s anyway) and measured positions from
/rsp/hw/joint_states_measured (rsp_hw read_positions:=cycle, one servo per message); load = |target - measured|.
Older path, with the vendor driver: temperature and voltage polled from the vendor service
`servo_srv` [/ros_robot_controller/bus_servo/get_state], ONE servo per call at `poll_hz` [2 Hz] (the
reads share the serial bus with the walking commands), only if poll_servos [false] is true; the
load estimate is |target - read position| from the same reads.

Parameters: port [8080], bind [0.0.0.0], cmd_topic, image_topic [/depth_cam/rgb/image_raw], limits
[-0.10, 0.18, 0.08, 0.5] (the policy's range), cmd_timeout, poll_servos, poll_hz, servo_srv,
servo_tables (servos.yaml, servos_arm.yaml), arm_states [""] and arm_targets [""]: second JointState
topics with the arm's angles and targets, of which only joint1..5 are taken (simulator: arm_joint_states;
robot: /controller_manager/joint_states and arm/joint_targets, board.launch.py), leg_effort_limit [2.45 N m] and arm_effort_limits
[2.45, 2.45, 1.18, 1.18, 1.18]: the colour scale of the simulator's torque, the effort limits of the
simulated actuators (rl/.../walk_asset.py EFFORT, site_robot.py ARM_EFFORT), camera_hz [8], camera_width [480],
depth_topic [/depth_cam/depth/image_raw], depth_range [0.25, 3.0] m (the colour scale; the camera sees from 0.3 m).
Seam detection (12/20, user: on the page, but only while welding; both automatic and by a button): seam_url
[http://127.0.0.1:8090; "" off] is the TensorRT seam viewer on the Jetson host (tools/jetson/seam_view.py; the
container shares the host's network). Its state is read every second into /state "seam" (null: no viewer). While
it is on (the weld program switched it on, or the page's button), /camera.jpg is the viewer's picture with the seam,
its start S and end E drawn; otherwise the plain camera. POST /seam {"on": bool} is the button (the viewer's
"manual" switch); the weld program's switch is its own and the button does not turn it off.
Weld button (12/21, user: "용접 시작 버튼하나 넣어줘 보행 옆에"): weld_url [http://127.0.0.1:8092; "" off] is
tools/jetson/weld_listener.py on the Jetson host, which runs choi's weld_run.py through weld_ros.py (rsp_hw keeps
the board). POST /weld starts it (refused while walking, standing up, in e-stop or already welding); its state is
read every second into /state "weld" {running, rc, started, log} (null: no listener). The e-stop also sends it
/weld/stop (SIGINT), on top of rosboard's own /rsp/stop.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, Image, Imu, JointState, LaserScan
from std_msgs.msg import Bool, String

from .core import (ARM_JOINTS, LEG_JOINTS, ServoTable, clamp_cmd, depth_view, downsample_scan, load_level, rpy_from_quat,
                   temp_level)


WALKS = ("walk_flat", "walk_stairs", "walk_gait")   # the walking modes (each switches a runner on)

ASSET_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
               ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8", ".png": "image/png"}


def _share(*parts) -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory(parts[0])).joinpath(*parts[1:])
    except Exception:  # noqa: BLE001  not installed: the source tree
        return Path(__file__).resolve().parents[2].joinpath(*parts)


class Dashboard(Node):
    def __init__(self):
        super().__init__("dashboard")
        p = self.declare_parameter
        p("port", 8080)
        p("bind", "0.0.0.0")
        p("cmd_topic", "cmd_vel_teleop")
        p("image_topic", "/depth_cam/rgb/image_raw")
        p("limits", [-0.10, 0.18, 0.08, 0.5])
        p("cmd_timeout", 0.5)
        p("poll_servos", False)
        p("poll_hz", 2.0)
        p("servo_srv", "/ros_robot_controller/bus_servo/get_state")
        p("servo_tables", [str(_share("rsp_description", "config", "servos.yaml")),
                           str(_share("rsp_description", "config", "servos_arm.yaml"))])
        p("arm_states", "")
        p("arm_targets", "")
        p("leg_effort_limit", 2.45)
        p("arm_effort_limits", [2.45, 2.45, 1.18, 1.18, 1.18])
        p("camera_hz", 8.0)
        p("camera_width", 480)
        p("depth_topic", "/depth_cam/depth/image_raw")
        p("depth_range", [0.25, 3.0])
        p("policy_dir", "")
        p("runner_node", "runner")
        p("stand_s", 5.0)                         # 12/06 user: 2 s -> 5 s
        p("settle_s", 1.0)
        p("stairs_limits", [-0.05, 0.10, 0.0, 0.30])
        p("gait_runner_node", "")
        p("arm_pose", "")
        p("arm_pose_topic", "arm_pose/joint_targets")
        p("gait_limits", [-0.10, 0.15, 0.08, 0.4])
        p("torque_topic", "/rsp/hw/torque")
        p("legs_armed", False)
        p("seam_url", "http://127.0.0.1:8090")
        p("weld_url", "http://127.0.0.1:8092")
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.limits = [float(v) for v in g("limits")]
        self.cmd_timeout = float(g("cmd_timeout"))
        self.effort_limit = {n: float(g("leg_effort_limit")) for n in LEG_JOINTS}
        self.effort_limit.update(zip(ARM_JOINTS, (float(v) for v in g("arm_effort_limits"))))
        self.cam_period, self.cam_w = 1.0 / float(g("camera_hz")), int(g("camera_width"))
        self.depth_range = [float(v) for v in g("depth_range")]
        tables = []
        for f in g("servo_tables"):
            try:
                tables.append(yaml.safe_load(open(f)))
            except OSError:
                self.get_logger().warn(f"dashboard: no servo table {f}")
        self.servos = ServoTable(tables)

        self.lock = threading.RLock()                 # note() and can() are also called with it held
        self.s = {"battery": None, "scan": None, "imu": None, "source": None, "joints": {}, "targets": {},
                  "servo": {}, "cmd_sent": [0.0, 0.0, 0.0], "estop": False, "log": []}
        self.t = {}                                   # topic -> wall time of its last message
        self.jpeg, self.jpeg_t, self.cam_last = None, 0.0, 0.0
        self.djpeg, self.djpeg_t, self.depth_last, self.depth_stats = None, 0.0, 0.0, None
        self.web_cmd, self.web_cmd_t, self.sending = (0.0, 0.0, 0.0), 0.0, False
        self.flat_limits = list(self.limits)
        self.stairs_limits = [float(v) for v in g("stairs_limits")]
        self.gait_limits = [float(v) for v in g("gait_limits")]
        self.arm_pose = [float(v) for v in str(g("arm_pose")).split(",") if v.strip()]
        if self.arm_pose and len(self.arm_pose) != len(ARM_JOINTS):
            raise RuntimeError(f"arm_pose needs {len(ARM_JOINTS)} angles ({ARM_JOINTS}), got {g('arm_pose')}")
        self.pub_arm_pose = self.create_publisher(JointState, g("arm_pose_topic"), 10) if self.arm_pose else None
        self.stand_s, self.settle_s = float(g("stand_s")), float(g("settle_s"))
        self.legs_armed = bool(g("legs_armed"))
        self.default_pose, self.policy_name = None, None
        if g("policy_dir"):
            try:
                pj = json.load(open(os.path.join(g("policy_dir"), "policy.json")))
                dp = pj["default_joint_pos"]
                self.default_pose = {n: float(dp[n]) for n in LEG_JOINTS}
                self.policy_name = os.path.basename(os.path.normpath(g("policy_dir")))
            except (OSError, KeyError, ValueError, TypeError) as e:
                self.get_logger().error(f"dashboard: no default pose from {g('policy_dir')}: {e}")
        # mode: unknown | limp | standing | stand | settling | walk_flat | walk_stairs | walk_gait
        self.mode, self.mode_t, self.ramp = "unknown", time.monotonic(), None

        self.pub_cmd = self.create_publisher(Twist, g("cmd_topic"), 10)
        self.pub_stop = self.create_publisher(Bool, "stop", 10)
        self.pub_arm_stop = self.create_publisher(Bool, "arm/stop", 10)
        self.create_subscription(BatteryState, "battery", self._battery, 5)
        self.create_subscription(LaserScan, "scan", self._scan, 5)
        self.create_subscription(Imu, "imu", self._imu, 20)
        self.create_subscription(JointState, "joint_states", self._joints, 20)
        if g("arm_states"):
            self.create_subscription(JointState, g("arm_states"), lambda m: self._joints(m, ARM_JOINTS), 20)
        if g("arm_targets"):
            self.create_subscription(JointState, g("arm_targets"), lambda m: self._targets(m, ARM_JOINTS), 20)
        self.create_subscription(JointState, "joint_targets", self._targets, 20)
        self.create_subscription(String, "source", lambda m: self._set("source", m.data), 10)
        self.create_subscription(Image, g("image_topic"), self._image, 2)
        self.create_subscription(Image, g("depth_topic"), self._depth, 2)
        from diagnostic_msgs.msg import DiagnosticArray
        self.create_subscription(DiagnosticArray, "/diagnostics", self._diag, 5)
        self.create_subscription(JointState, "/rsp/hw/joint_states_measured", self._measured, 50)
        self.hw_t = 0.0                               # last servo data from rsp_hw
        self.create_timer(0.05, self._drive)
        self.pub_targets = self.create_publisher(JointState, "joint_targets", 10)
        self.pub_torque = self.create_publisher(Bool, g("torque_topic"), 10)
        from rcl_interfaces.srv import SetParameters
        self.SetParameters = SetParameters
        # walking mode -> the runner it switches on (walk_gait only if the second runner was started)
        self.mode_runner = {"walk_flat": g("runner_node"), "walk_stairs": g("runner_node")}
        if g("gait_runner_node"):
            self.mode_runner["walk_gait"] = g("gait_runner_node")
        self.runner_cli = {n: self.create_client(SetParameters, f"{n}/set_parameters")
                           for n in set(self.mode_runner.values())}
        self.create_timer(0.05, self._mode_tick)
        # the runner may also be switched from a terminal (ros2 param set): follow it (12/06: the page thought
        # walking was off, allowed torque-off, and the runner's next target turned the torque back on)
        from rcl_interfaces.msg import ParameterEvent
        self.runner_on, self.torque_off_at = False, None
        self.create_subscription(ParameterEvent, "/parameter_events", self._param_event, 20)

        self.srv_client, self.poll_ids, self.poll_k, self.poll_future = None, [], 0, None
        if g("poll_servos"):
            try:
                from ros_robot_controller_msgs.srv import GetBusServoState
                self.GetBusServoState = GetBusServoState
                self.srv_client = self.create_client(GetBusServoState, g("servo_srv"))
                self.poll_ids = [self.servos.by_name[n].id for n in LEG_JOINTS + ARM_JOINTS if n in self.servos.by_name]
                self.create_timer(1.0 / float(g("poll_hz")), self._poll)
                self.note(f"servo polling: {len(self.poll_ids)} servos, one every {1.0 / float(g('poll_hz')):.1f} s")
            except ImportError:
                self.note("servo polling asked for, but ros_robot_controller_msgs is not here")

        self.html = _share("rsp_dashboard", "web", "index.html").read_text(encoding="utf-8")
        # demo page (12/06, user request "시연용 웹"): full-screen arm camera with the controls laid over it,
        # same endpoints as the control page; at /demo
        demo = _share("rsp_dashboard", "web", "demo.html")
        self.demo_html = demo.read_text(encoding="utf-8") if demo.exists() else None
        # 12/20 (user: phones drive with a joystick): the mobile page at /m
        mobile = _share("rsp_dashboard", "web", "mobile.html")
        self.mobile_html = mobile.read_text(encoding="utf-8") if mobile.exists() else None
        # 12/11: the demo page (the 12/09 glass-sidebar version) loads its font, icons, CSS and JS from web/assets/
        self.assets = _share("rsp_dashboard", "web", "assets")
        self.seam_url, self.seam = str(g("seam_url")).rstrip("/"), None
        if self.seam_url:
            threading.Thread(target=self._seam_poll, daemon=True).start()
        self.weld_url, self.weld = str(g("weld_url")).rstrip("/"), None
        if self.weld_url:
            threading.Thread(target=self._weld_poll, daemon=True).start()
        self.server = ThreadingHTTPServer((g("bind"), int(g("port"))), self._handler())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.note(f"dashboard on http://{g('bind')}:{g('port')} (commands -> {g('cmd_topic')})")

    # ---- state
    def note(self, text: str):
        self.get_logger().info(text)
        with self.lock:
            self.s["log"] = (self.s["log"] + [[time.strftime("%H:%M:%S"), text]])[-60:]

    def _set(self, key, value):
        with self.lock:
            self.s[key] = value
            self.t[key] = time.monotonic()

    def _battery(self, m: BatteryState):
        pct = m.percentage if math.isfinite(m.percentage) else None
        self._set("battery", {"v": round(m.voltage, 2), "pct": None if pct is None else round(100 * pct)})

    def _scan(self, m: LaserScan):
        self._set("scan", {"pts": downsample_scan(list(m.ranges), m.angle_min, m.angle_increment, 240), "max": m.range_max})

    def _imu(self, m: Imu):
        q = m.orientation
        r, p_, y = rpy_from_quat(q.x, q.y, q.z, q.w)
        self._set("imu", {"roll": round(math.degrees(r), 1), "pitch": round(math.degrees(p_), 1), "yaw": round(math.degrees(y), 1)})

    def _joints(self, m: JointState, only=None):
        with self.lock:
            for i, n in enumerate(m.name):
                if only is not None and n not in only:
                    continue
                j = self.s["joints"].setdefault(n, {})
                if i < len(m.position):
                    j["pos"] = m.position[i]
                if i < len(m.effort) and math.isfinite(m.effort[i]):
                    j["effort"] = m.effort[i]
            self.t["joints"] = time.monotonic()

    def _targets(self, m: JointState, only=None):
        with self.lock:
            for n, v in zip(m.name, m.position):
                if only is None or n in only:
                    self.s["targets"][n] = v
            self.t["targets"] = time.monotonic()

    def _image(self, m: Image):
        now = time.monotonic()
        if now - self.cam_last < self.cam_period or m.encoding not in ("bgr8", "rgb8"):
            return
        self.cam_last = now
        import cv2
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3)
        if m.encoding == "rgb8":
            img = img[..., ::-1]
        if img.shape[1] > self.cam_w:
            img = cv2.resize(img, (self.cam_w, int(img.shape[0] * self.cam_w / img.shape[1])))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.lock:
                self.jpeg, self.jpeg_t = buf.tobytes(), now

    def _depth(self, m: Image):
        now = time.monotonic()
        if now - self.depth_last < self.cam_period or m.encoding not in ("16UC1", "mono16", "32FC1"):
            return
        self.depth_last = now
        import cv2
        if m.encoding == "32FC1":
            d = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.step // 4)[:, :m.width].astype(np.float32)
        else:
            d = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.step // 2)[:, :m.width].astype(np.float32) / 1000.0
        img, stats = depth_view(d, *self.depth_range)
        if img.shape[1] > self.cam_w:
            img = cv2.resize(img, (self.cam_w, int(img.shape[0] * self.cam_w / img.shape[1])), interpolation=cv2.INTER_NEAREST)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.djpeg, self.djpeg_t, self.depth_stats = buf.tobytes(), now, stats

    def _diag(self, m):
        for st in m.status:
            if not st.name.startswith("rsp_hw"):
                continue
            now = time.monotonic()
            with self.lock:
                for kv in st.values:
                    k = kv.key
                    if not k.startswith("servo_") or kv.value in ("None", ""):
                        continue
                    _, sid, what = k.split("_", 2)
                    sv = self.servos.by_id.get(int(sid))
                    if sv is None:
                        continue
                    d = self.s["servo"].setdefault(sv.name, {})
                    if what == "temp":
                        d["temp"] = int(float(kv.value))
                    elif what == "mv":
                        d["volt"] = round(float(kv.value) / 1000.0, 2)
                self.hw_t = now

    def _measured(self, m: JointState):
        now = time.monotonic()
        with self.lock:
            for n, v in zip(m.name, m.position):
                d = self.s["servo"].setdefault(n, {})
                d["pos"], d["t"] = float(v), now
            self.hw_t = now

    def _poll(self):
        """one servo per call: position, temperature, voltage (vendor service)"""
        if self.srv_client is None or not self.poll_ids or not self.srv_client.service_is_ready():
            return
        if self.poll_future is not None and not self.poll_future.done():
            return
        sid = self.poll_ids[self.poll_k % len(self.poll_ids)]
        self.poll_k += 1
        from ros_robot_controller_msgs.msg import GetBusServoCmd
        req = self.GetBusServoState.Request()
        req.cmd = [GetBusServoCmd(id=sid, get_position=1, get_temperature=1, get_voltage=1)]
        self.poll_future = self.srv_client.call_async(req)
        self.poll_future.add_done_callback(lambda f, sid=sid: self._polled(sid, f))

    def _polled(self, sid, fut):
        try:
            r = fut.result()
        except Exception:  # noqa: BLE001
            return
        if not r.success or not r.state:
            return
        st = r.state[0]
        name = self.servos.by_id[sid].name
        d = {"t": time.monotonic()}
        if len(st.position):
            d["pulse"] = int(st.position[0])
            d["pos"] = self.servos.rad(name, st.position[0])
        if len(st.temperature):
            d["temp"] = int(st.temperature[0])
        if len(st.voltage):
            d["volt"] = round(st.voltage[0] / 1000.0, 2)
        with self.lock:
            self.s["servo"][name] = d

    # ---- driving
    def _drive(self):
        now = time.monotonic()
        with self.lock:
            estop = self.s["estop"]
            fresh = now - self.web_cmd_t <= self.cmd_timeout
            v = self.web_cmd
        if estop:
            v, send = (0.0, 0.0, 0.0), True
        elif fresh:
            send = True
        elif self.sending:                            # the keys were let go / the page went quiet: one zero
            v, send = (0.0, 0.0, 0.0), True
            self.sending = False
        else:
            send = False
        if send:
            if not estop and fresh:
                self.sending = True
            t = Twist()
            t.linear.x, t.linear.y, t.angular.z = v
            self.pub_cmd.publish(t)
            with self.lock:
                self.s["cmd_sent"] = [round(x, 3) for x in v]
        if estop:
            self.pub_stop.publish(Bool(data=True))

    def web_drive(self, vx, vy, wz):
        with self.lock:
            if self.s["estop"]:
                return False
            self.web_cmd, self.web_cmd_t = clamp_cmd(vx, vy, wz, self.limits), time.monotonic()
        return True

    def web_estop(self, on: bool):
        with self.lock:
            changed = self.s["estop"] != on
            self.s["estop"] = on
            self.web_cmd, self.web_cmd_t = (0.0, 0.0, 0.0), 0.0
        self.pub_stop.publish(Bool(data=on))
        if on:
            self.pub_arm_stop.publish(Bool(data=True))
            if self.weld and self.weld.get("running"):   # rosboard stops it on /rsp/stop too; SIGINT as well
                threading.Thread(target=self._weld_stop, daemon=True).start()
            t = Twist()
            self.pub_cmd.publish(t)
            # 12/06 (user: "비상정지도 일단 무조건 토크끄기로"): the emergency stop also cuts the servo torque,
            # every time it is pressed; the robot drops. Needs our board driver (it owns /rsp/hw/torque).
            if self._torque_listener():
                self._torque_off_now()
        if changed:
            self.note(("EMERGENCY STOP: torque off (servos limp), cmd zero, cmd_gate stop, arm stopped"
                       if self._torque_listener() else
                       "EMERGENCY STOP: cmd zero, cmd_gate stop, arm stopped (torque NOT cut: no board driver on "
                       + self.get_parameter("torque_topic").value + ")") if on else "emergency stop released")

    def _torque_listener(self) -> bool:
        return self.count_subscribers(self.get_parameter("torque_topic").value) > 0

    def _torque_off_now(self):
        """runner off, any stand ramp dropped, torque off now and once more 0.3 s later (a target already on its way
        from the runner would switch the servos back on: rsp_hw ends limp on a move command)"""
        with self.lock:
            self._runner_enabled(False)
            self.ramp = None
            self.pub_torque.publish(Bool(data=False))
            self.torque_off_at = time.monotonic() + 0.3
            self._set_mode("limp")

    # ---- robot modes (buttons)
    def _runner_enabled(self, on: bool, mode: str = ""):
        """on: switch on the runner of walking mode `mode`; off: switch off every runner (whichever was on)"""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        req = self.SetParameters.Request()
        req.parameters = [Parameter(name="enabled", value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=on))]
        for name in ([self.mode_runner[mode]] if on else list(self.runner_cli)):
            fut = self.runner_cli[name].call_async(req)
            fut.add_done_callback(lambda f, n=name: self.note(f"walking policy {'ON' if on else 'off'} ({n})"
                                                              if f.exception() is None else f"{n} did not answer: {f.exception()}"))

    def _param_event(self, e):
        runner = next((n for n in self.runner_cli if e.node.endswith("/" + n)), None)
        if runner is None:
            return
        for prm in list(e.changed_parameters) + list(e.new_parameters):
            if prm.name != "enabled":
                continue
            on = bool(prm.value.bool_value)
            with self.lock:
                self.runner_on = on
                mine = self.mode in WALKS and self.mode_runner.get(self.mode) == runner
                if on and not mine:
                    mode = "walk_gait" if self.mode_runner.get("walk_gait") == runner else "walk_flat"
                    self._set_mode(mode)
                    self.limits = list(self.gait_limits if mode == "walk_gait" else self.flat_limits)
                    self.note(f"walking policy ({runner}) turned ON from outside the page")
                elif not on and mine:
                    self._set_mode("unknown")
                    self.note(f"walking policy ({runner}) turned off from outside the page: press 기본자세")

    def _set_mode(self, mode: str):
        self.mode, self.mode_t = mode, time.monotonic()

    def can(self) -> dict:
        """what each button may do now: None = allowed, else the reason in words (shown on the page)"""
        walking = self.mode in WALKS
        busy = self.mode in ("standing", "settling")
        estop = self.s["estop"]
        r = {}
        r["stand"] = ("비상 정지 중" if estop else "정책(policy_dir)이 없어 기본자세를 모름" if self.default_pose is None
                      else "움직이는 중" if busy else None)
        walk = ("비상 정지 중" if estop else "보행 정책이 없음(policy_dir)" if self.default_pose is None
                else "움직이는 중" if busy else None if walking or self.mode == "stand" else "먼저 기본자세")
        for d, done in (("walk_flat", "이미 평지 보행"), ("walk_stairs", "이미 계단 보행"), ("walk_gait", "이미 새 보행")):
            name = self.mode_runner.get(d)
            r[d] = ("새 보행 정책이 없음(gait_policy_dir)" if name is None
                    else done if self.mode == d
                    else walk if walk is not None
                    else "보행 노드가 없음" if not self.runner_cli[name].service_is_ready()
                    # a different runner: stop and stand first (the page's 기본자세)
                    else "보행 중: 먼저 기본자세" if walking and self.mode_runner.get(self.mode) != name
                    else None)
        # 12/06 (user: "토크 끄기는 항상 가능하게"): also while walking or moving; only our driver can do it
        r["torque_off"] = "우리 보드 드라이버(hw:=rsp, 읽기 전용 아님)에서만" if not self._torque_listener() else None
        return r

    def web_mode(self, do: str):
        with self.lock:
            why = self.can().get(do, "모르는 동작")
            if why is not None:
                return False, why
            if do == "stand":
                if self.mode in WALKS:
                    self.web_cmd, self.web_cmd_t = (0.0, 0.0, 0.0), 0.0
                    self._set_mode("settling")
                else:
                    self._start_ramp(self.s["joints"])
            elif do in WALKS:
                self.limits = list({"walk_stairs": self.stairs_limits, "walk_gait": self.gait_limits}.get(do, self.flat_limits))
                was = self.mode
                self._set_mode(do)
                if was == "stand":
                    self._runner_enabled(True, do)
            elif do == "torque_off":
                self._torque_off_now()
        self.note({"stand": "기본자세로", "walk_flat": "평지 보행 (속도 상한 보통)", "walk_stairs": "계단 보행 (속도 상한 낮춤)",
                   "walk_gait": "새 보행 (기준 걸음새만, 평지)",
                   "torque_off": "토크 해제: 서보 힘 빠짐"}[do])
        return True, None

    def _start_ramp(self, joints: dict):
        """called with the lock held; joints: name -> {"pos"} or name -> angle"""
        start = {}
        for n in LEG_JOINTS:
            v = joints.get(n)
            v = v.get("pos") if isinstance(v, dict) else v
            if v is None:
                self.note(f"stand: no angle for {n}, not moving")
                return
            start[n] = float(v)
        arm = None
        if self.arm_pose:
            got = [self.s["joints"].get(n, {}).get("pos") for n in ARM_JOINTS]
            if all(v is not None for v in got):
                arm = [float(v) for v in got]
            else:
                self.note("stand: no arm angles yet, the arm is left where it is")
        self.ramp = (start, time.monotonic(), arm)
        self._set_mode("standing")

    def _mode_tick(self):
        now = time.monotonic()
        with self.lock:
            if self.torque_off_at is not None and now >= self.torque_off_at:
                self.torque_off_at = None
                self.pub_torque.publish(Bool(data=False))
            if self.mode == "settling" and now - self.mode_t >= self.settle_s:
                self._runner_enabled(False)
                self.limits = list(self.flat_limits)
                src = {n: self.s["targets"].get(n, self.s["joints"].get(n, {}).get("pos")) for n in LEG_JOINTS}
                self._start_ramp(src)
                if self.mode == "settling":           # no angles: stay where it is
                    self._set_mode("unknown")
            if self.mode != "standing" or self.ramp is None:
                return
            if self.s["estop"]:                   # hold where the ramp is
                return
            start, t0, arm = self.ramp
            u = min(1.0, (now - t0) / self.stand_s)
            k = u * u * (3 - 2 * u)
            m = JointState()
            m.header.stamp = self.get_clock().now().to_msg()
            m.name = list(LEG_JOINTS)
            m.position = [start[n] + k * (self.default_pose[n] - start[n]) for n in LEG_JOINTS]
            ma = None
            if arm is not None:
                ma = JointState()
                ma.header.stamp = m.header.stamp
                ma.name = list(ARM_JOINTS)
                ma.position = [a + k * (b - a) for a, b in zip(arm, self.arm_pose)]
            if u >= 1.0:
                self.ramp = None
                self._set_mode("stand")
        self.pub_targets.publish(m)
        if ma is not None:
            self.pub_arm_pose.publish(ma)
        if u >= 1.0:
            self.note("기본자세 도착")

    # ---- seam detection (the TensorRT seam viewer on the host, seam_url)
    def _seam_call(self, path: str, body: dict | None = None, timeout: float = 0.5):
        req = urllib.request.Request(self.seam_url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()

    def _seam_poll(self):
        was = None
        while True:
            try:
                code, body = self._seam_call("/seam")
                st = json.loads(body) if code == 200 else None
            except Exception:                         # noqa: BLE001  (no viewer: null on the page)
                st = None
            on = bool(st and st.get("on"))
            if was is not None and on != was:
                why = "용접 중" if st and st.get("weld") else "버튼"
                self.note(f"용접선 검출 {'켜짐 (' + why + ')' if on else '꺼짐'}")
            was = on if st is not None else None
            self.seam = st
            time.sleep(1.0)

    def seam_frame(self) -> bytes | None:
        """The viewer's drawn picture while detection is on, else None (the plain camera then)."""
        st = self.seam
        if not (st and st.get("on")):
            return None
        try:
            code, body = self._seam_call("/frame.jpg", timeout=0.3)
            return body if code == 200 and body else None
        except Exception:                             # noqa: BLE001
            return None

    def web_seam(self, on: bool):
        if not self.seam_url:
            return False, "검출기 주소(seam_url)가 비어 있음"
        try:
            code, body = self._seam_call("/seam", {"src": "manual", "on": on})
        except Exception:                             # noqa: BLE001
            return False, "검출기가 꺼져 있음 (tools/jetson/seam_view.sh host)"
        if code != 200:
            return False, f"검출기 응답 {code}"
        self.seam = json.loads(body)
        return True, None

    # ---- weld button (weld_listener.py on the host, weld_url)
    def _weld_call(self, path: str, post: bool = False, timeout: float = 1.0):
        req = urllib.request.Request(self.weld_url + path, data=b"{}" if post else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:           # 409 carries the reason
            return e.code, json.loads(e.read() or b"{}")

    def _weld_poll(self):
        was = None
        while True:
            try:
                code, st = self._weld_call("/weld")
                st = st if code == 200 else None
            except Exception:                         # noqa: BLE001  (no listener: null on the page)
                st = None
            run = bool(st and st.get("running"))
            if was and not run and st is not None:
                rc = st.get("rc")
                self.note("용접 완료" if rc == 0 else f"용접 실패 (종료코드 {rc}) — {st.get('log')}")
            was = run if st is not None else None
            self.weld = st
            time.sleep(1.0)

    def _weld_stop(self):
        try:
            self._weld_call("/weld/stop", post=True)
            self.note("용접 중단 (SIGINT)")
        except Exception:                             # noqa: BLE001
            pass

    def web_weld(self):
        if not self.weld_url:
            return False, "용접 실행기 주소(weld_url)가 비어 있음"
        with self.lock:
            estop = self.s["estop"]
        if estop:
            return False, "비상 정지 중"
        if self.mode in WALKS:
            return False, "보행 중: 기본자세를 먼저 누르세요"
        if self.mode in ("standing", "settling"):
            return False, "자세를 바꾸는 중: 기본자세 도착 뒤에"
        if self.weld and self.weld.get("running"):
            return False, "이미 용접 중"
        try:
            code, j = self._weld_call("/weld/start", post=True, timeout=3.0)
        except Exception:                             # noqa: BLE001
            return False, "용접 실행기가 꺼져 있음 (젯슨 호스트에서 tools/jetson/weld_listener.py)"
        if j.get("weld") is not None:
            self.weld = j["weld"]
        if code != 200:
            return False, j.get("why") or f"용접 실행기 응답 {code}"
        self.note(f"용접 시작 — 로그 {self.weld.get('log') if self.weld else ''}")
        return True, None

    # ---- the page's view of the robot
    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.lock:
            s = self.s
            age = {k: round(now - v, 2) for k, v in self.t.items()}
            joints = []
            for name in LEG_JOINTS + ARM_JOINTS:
                j, tg, sv = s["joints"].get(name, {}), s["targets"].get(name), s["servo"].get(name, {})
                pos = sv.get("pos", j.get("pos"))
                err = (tg - sv["pos"]) if (tg is not None and "pos" in sv and now - sv.get("t", -1e9) < 10.0) else None
                eff = j.get("effort")
                joints.append({"name": name, "target": None if tg is None else round(tg, 3),
                               "pos": None if pos is None else round(pos, 3),
                               "effort": None if eff is None else round(eff, 2),
                               "err": None if err is None else round(err, 3),
                               "temp": sv.get("temp"), "volt": sv.get("volt"),
                               "load": load_level(err, eff, self.effort_limit.get(name) if eff is not None else None),
                               "heat": temp_level(sv.get("temp"))})
            return {"battery": s["battery"], "scan": s["scan"], "imu": s["imu"], "source": s["source"],
                    "estop": s["estop"], "cmd_sent": s["cmd_sent"], "joints": joints, "age": age,
                    "camera_age": None if self.jpeg is None else round(now - self.jpeg_t, 2),
                    "depth_age": None if self.djpeg is None else round(now - self.djpeg_t, 2),
                    "depth": self.depth_stats, "depth_range": self.depth_range, "seam": self.seam, "weld": self.weld,
                    "limits": self.limits, "polling": self.srv_client is not None or now - self.hw_t < 5.0, "log": s["log"][-30:],
                    "ctl": {"mode": self.mode, "can": self.can(), "policy": self.policy_name, "armed": self.legs_armed,
                            "gait": "walk_gait" in self.mode_runner,
                            "stand_s": self.stand_s}}

    def _handler(self):
        node = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):                # quiet
                pass

            def _send(self, code, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]     # the demo page takes view options as a query (?tab=legs)
                # 12/11 (user): the demo page is the main page at /; the control page moved to /control
                if path in ("/", "/demo", "/demo.html") and node.demo_html is not None:
                    self._send(200, node.demo_html.encode(), "text/html; charset=utf-8")
                elif path in ("/m", "/mobile", "/mobile.html") and node.mobile_html is not None:
                    self._send(200, node.mobile_html.encode(), "text/html; charset=utf-8")
                elif path in ("/", "/control", "/index.html"):
                    self._send(200, node.html.encode(), "text/html; charset=utf-8")
                elif path.startswith("/assets/"):
                    rel = Path(path[len("/assets/"):])
                    f = node.assets / rel
                    # nothing outside web/assets: no "..", no absolute path (checked on the name, not resolved:
                    # a symlink install points the files into the source tree)
                    if rel.parts and ".." not in rel.parts and not rel.is_absolute() and f.is_file():
                        self._send(200, f.read_bytes(), ASSET_TYPES.get(f.suffix, "application/octet-stream"))
                    else:
                        self._send(404, b"not found", "text/plain")
                elif self.path.startswith("/state"):
                    self._send(200, json.dumps(node.snapshot()).encode(), "application/json")
                elif self.path.startswith("/camera.jpg") and (sj := node.seam_frame()) is not None:
                    self._send(200, sj, "image/jpeg")         # detection on: the picture with the seam drawn
                elif self.path.startswith("/camera.jpg") or self.path.startswith("/depth.jpg"):
                    with node.lock:
                        jpg = node.jpeg if self.path.startswith("/camera") else node.djpeg
                    if jpg is None:
                        self._send(204, b"", "image/jpeg")
                    else:
                        self._send(200, jpg, "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0") or 0)
                try:
                    data = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    self._send(400, b"bad json", "text/plain")
                    return
                if self.path == "/cmd":
                    ok = node.web_drive(float(data.get("vx", 0)), float(data.get("vy", 0)), float(data.get("wz", 0)))
                    self._send(200 if ok else 409, json.dumps({"ok": ok}).encode(), "application/json")
                elif self.path == "/mode":
                    ok, why = node.web_mode(str(data.get("do", "")))
                    self._send(200 if ok else 409, json.dumps({"ok": ok, "why": why}).encode(), "application/json")
                elif self.path == "/estop":
                    node.web_estop(bool(data.get("on", True)))
                    self._send(200, b'{"ok": true}', "application/json")
                elif self.path == "/weld":
                    ok, why = node.web_weld()
                    self._send(200 if ok else 409, json.dumps({"ok": ok, "why": why, "weld": node.weld}).encode(),
                               "application/json")
                elif self.path == "/seam":
                    ok, why = node.web_seam(bool(data.get("on", True)))
                    self._send(200 if ok else 409, json.dumps({"ok": ok, "why": why, "seam": node.seam}).encode(),
                               "application/json")
                else:
                    self._send(404, b"not found", "text/plain")

        return H


def main():
    rclpy.init()
    node = Dashboard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            t = Twist()
            node.pub_cmd.publish(t)                   # leave a zero behind
        except Exception:  # noqa: BLE001
            pass
        node.server.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
