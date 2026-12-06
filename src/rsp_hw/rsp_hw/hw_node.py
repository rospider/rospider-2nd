"""ROS 2 node `rsp_hw`: our driver for the ROSpider controller board, in place of the vendor's
ros_robot_controller + servo_controller (final-plan.md 5, board-plan.md "rsp_hw").

It keeps the vendor's topic and service names, so every other node (rsp_sensors adapters, the vendor
imu_filter, joy_teleop, servo_bridge, arm nodes, the dashboard) runs unchanged:

  publishes  /ros_robot_controller/imu_raw   sensor_msgs/Imu (board frame `imu_frame`; m/s^2, rad/s; no
                                             orientation: all zero, as the vendor) - every IMU frame
             /ros_robot_controller/battery   std_msgs/UInt16 [mV]
             /ros_robot_controller/joy       sensor_msgs/Joy (the vendor's axis / button layout)
             /ros_robot_controller/button    ros_robot_controller_msgs/ButtonState
             /controller_manager/joint_states  sensor_msgs/JointState at `joint_state_hz`: the last
                                             COMMANDED angle of every known servo (what the vendor
                                             publishes too), but starting from the angles READ at start-up
                                             instead of the vendor's fixed 500 pulses
  subscribes /servo_controller               servo_controller_msgs/ServosPosition (unit pulse, rad or deg)
  services   /ros_robot_controller/bus_servo/get_state  (GetBusServoState: position, voltage, temperature,
                                             torque, id, offset, limits; a servo that does not answer
                                             gives empty fields instead of hanging the node)
             /ros_robot_controller/init_finish, /controller_manager/init_finish  (Trigger, always true)
And new:
  /rsp/hw/joint_states_measured  sensor_msgs/JointState, ONE joint per message, stamped when its answer
                                 arrived (read_positions: cycle)
  /diagnostics                   board link (frames, checksum errors, read timeouts, IMU rate), battery,
                                 servos that did not answer, servo temperature and voltage (one servo
                                 every `health_period` s)

Angles <-> pulses use OUR servo tables (rsp_description config servos.yaml, servos_arm.yaml), the same as
servo_bridge, so a commanded pulse comes back as the angle it was sent for. Ids not in a table are
refused, except `extra_joints` ("name:id", default r_joint:24 = the end-effector servo, direction +1).

It never moves a servo by itself: no start pose, nothing on exit (the servos hold where they are).
Torque (12/06, user request: a torque-off button on the control page): /rsp/hw/torque (std_msgs/Bool)
false = ALL servos limp (board command 0x0B, measured 11/05), true = all hold where they are now (0x0C).
While limp the positions are read continuously (`limp_reads_per_s`) and /controller_manager/joint_states
shows the MEASURED pose, so a following stand starts from where the legs really are; the first move
command ends limp (a move turns the servo's torque on). Not created with readonly. The page allows it
only when not walking, after a confirmation (a standing robot drops).

Parameters: device [/dev/rrc], baud [1000000], servo_maps [legs, arm], extra_joints, imu_frame [imu_link],
read_positions [startup | cycle | off], cycle_reads_per_s [20], read_timeout [0.03 s], health_period
[0.5 s, 0 = off], temp_warn [65 C], servo_voltage_warn [10200 mV], battery_warn [10200 mV],
joint_state_hz [50], readonly [false: true = never write to the servos, for the first run on the robot:
reads, IMU, battery and gamepad only].
"""
from __future__ import annotations

import math
import os
import threading
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, Joy
from std_msgs.msg import UInt16
from std_srvs.srv import Trigger

from .board import Board, SerialPort
from .servo_table import ServoTable


class HwNode(Node):
    def __init__(self, port=None):
        super().__init__("rsp_hw")
        p = self.declare_parameter
        p("device", "/dev/rrc")
        p("baud", 1_000_000)
        p("servo_maps", [""])
        p("extra_joints", ["r_joint:24"])
        p("imu_frame", "imu_link")
        p("read_positions", "startup")
        p("cycle_reads_per_s", 20.0)
        p("read_timeout", 0.03)
        p("health_period", 0.5)
        p("temp_warn", 65)
        p("servo_voltage_warn", 10200)
        p("battery_warn", 10200)
        p("joint_state_hz", 50.0)
        p("readonly", False)
        p("torque_topic", "/rsp/hw/torque")
        p("limp_reads_per_s", 120.0)
        g = lambda n: self.get_parameter(n).value          # noqa: E731
        maps = [m for m in g("servo_maps") if m]
        if not maps:
            from ament_index_python.packages import get_package_share_directory
            share = get_package_share_directory("rsp_description")
            maps = [os.path.join(share, "config", f) for f in ("servos.yaml", "servos_arm.yaml")]
        self.table = ServoTable.load(maps, g("extra_joints"))
        self.mode = g("read_positions")
        if self.mode not in ("startup", "cycle", "off"):
            raise RuntimeError(f"read_positions {self.mode}: startup, cycle or off")
        self.timeout = float(g("read_timeout"))
        self.imu_frame = g("imu_frame")
        self.readonly = bool(g("readonly"))

        self.pub_imu = self.create_publisher(Imu, "/ros_robot_controller/imu_raw", 10)
        self.pub_bat = self.create_publisher(UInt16, "/ros_robot_controller/battery", 1)
        self.pub_joy = self.create_publisher(Joy, "/ros_robot_controller/joy", 1)
        self.pub_btn = None
        try:
            from ros_robot_controller_msgs.msg import ButtonState
            self.ButtonState = ButtonState
            self.pub_btn = self.create_publisher(ButtonState, "/ros_robot_controller/button", 1)
        except ImportError:
            self.get_logger().warn("ros_robot_controller_msgs not found: no button topic, no get_state service")
        self.pub_js = self.create_publisher(JointState, "/controller_manager/joint_states", 1)
        self.pub_meas = self.create_publisher(JointState, "/rsp/hw/joint_states_measured", 50)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 1)

        self.lock = threading.Lock()
        self.imu_count = 0
        self.battery = None
        self.health = {}                      # id -> {"temp", "voltage", "t"}
        self.missing = set()
        self.commanded = {}                   # id -> pulse
        self.limp = False                     # torque off: joint_states follow reads
        if port is None:
            port = SerialPort(g("device"), int(g("baud")))
        self.board = Board(port, on_imu=self._on_imu, on_battery=self._on_battery,
                           on_gamepad=self._on_gamepad, on_button=self._on_button)
        self.get_logger().info(f"board on {getattr(port, 'device', port)}; servos {self.table.describe()}"
                               f"{'; READONLY: nothing is written to the servos' if self.readonly else ''}")

        self._startup_read()

        self.cb_io = ReentrantCallbackGroup()
        from servo_controller_msgs.msg import ServosPosition
        self.create_subscription(ServosPosition, "/servo_controller", self._on_command, 10, callback_group=self.cb_io)
        if not self.readonly:
            from std_msgs.msg import Bool
            self.create_subscription(Bool, g("torque_topic"), self._on_torque, 10, callback_group=self.cb_io)
        try:
            from ros_robot_controller_msgs.srv import GetBusServoState
            self.create_service(GetBusServoState, "/ros_robot_controller/bus_servo/get_state", self._get_state,
                                callback_group=self.cb_io)
        except ImportError:
            pass
        for name in ("/ros_robot_controller/init_finish", "/controller_manager/init_finish"):
            self.create_service(Trigger, name, self._init_finish)
        timers = MutuallyExclusiveCallbackGroup()
        self.create_timer(1.0 / float(g("joint_state_hz")), self._publish_joint_states, callback_group=timers)
        self.create_timer(1.0, self._publish_diagnostics, callback_group=timers)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._bus_worker, name="rsp_hw_bus", daemon=True)
        self._worker.start()

    # ---- start-up ----
    def _startup_read(self):
        ids = self.table.ids()
        if self.mode == "off":
            self.commanded = {i: self.table.center(i) for i in ids}
            self.get_logger().warn("read_positions off: joint_states start at the centre pulse, as the vendor")
            return
        t0 = time.monotonic()
        for i in ids:
            v = self.board.read(i, "position", self.timeout)
            if v is None:
                v = self.board.read(i, "position", self.timeout)        # once more
            if v is None:
                self.missing.add(i)
                self.commanded[i] = self.table.center(i)
            else:
                self.commanded[i] = int(v)
        msg = f"read {len(ids) - len(self.missing)}/{len(ids)} servo positions in {time.monotonic() - t0:.2f} s"
        if self.missing:
            names = [self.table.name(i) for i in sorted(self.missing)]
            self.get_logger().error(f"{msg}; NO ANSWER from ids {sorted(self.missing)} {names}: "
                                    "their joint_states start at the centre pulse")
        else:
            self.get_logger().info(msg)

    # ---- board -> ROS ----
    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _on_imu(self, t, value):
        acc, gyro = value
        m = Imu()
        m.header.stamp = self._stamp()
        m.header.frame_id = self.imu_frame
        m.orientation.w = 0.0
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = acc
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = gyro
        m.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        m.angular_velocity_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        m.linear_acceleration_covariance = [0.0004, 0.0, 0.0, 0.0, 0.0004, 0.0, 0.0, 0.0, 0.004]
        self.pub_imu.publish(m)
        self.imu_count += 1

    def _on_battery(self, t, mv):
        self.battery = mv
        self.pub_bat.publish(UInt16(data=int(mv)))

    def _on_gamepad(self, t, value):
        m = Joy()
        m.header.stamp = self._stamp()
        m.axes, m.buttons = [float(a) for a in value[0]], [int(b) for b in value[1]]
        self.pub_joy.publish(m)

    def _on_button(self, t, value):
        if self.pub_btn is not None:
            key, event = value
            state = 0 if event == 0x20 else 1 if event == 0x01 else None      # click / pressed, as the vendor
            if state is not None:
                self.pub_btn.publish(self.ButtonState(id=int(key), state=state))

    # ---- ROS -> board ----
    def _on_command(self, msg):
        if self.readonly:
            self.get_logger().warn("readonly: /servo_controller ignored", throttle_duration_sec=5.0)
            return
        unit = msg.position_unit or "pulse"
        pairs = []
        refused = []
        for sp in msg.position:
            sid = int(sp.id)
            if not self.table.known(sid):
                refused.append(sid)
                continue
            if unit == "pulse":
                pulse = float(sp.position)
            elif unit in ("rad", "deg"):
                a = float(sp.position) if unit == "rad" else math.radians(float(sp.position))
                pulse = self.table.rad_to_pulse(sid, a)
            else:
                self.get_logger().error(f"/servo_controller: unit '{unit}' (pulse, rad or deg)", throttle_duration_sec=2.0)
                return
            if not math.isfinite(pulse):
                refused.append(sid)
                continue
            pairs.append((sid, int(round(self.table.clamp(sid, pulse)))))
        if refused:
            self.get_logger().warn(f"/servo_controller: refused ids {sorted(set(refused))} (not in the servo tables)",
                                   throttle_duration_sec=2.0)
        if not pairs:
            return
        if self.board.move(float(msg.duration), pairs):
            with self.lock:
                self.commanded.update(pairs)
                if self.limp:
                    self.limp = False
                    self.get_logger().info("move command: torque back on (limp ended)")

    def _on_torque(self, msg):
        on = bool(msg.data)
        ids = self.table.ids()
        if not on:
            with self.lock:
                self.limp = True                  # reads start before the legs move
        sent = sum(1 for i in ids if self.board.torque(i, on))
        if on:
            with self.lock:
                self.limp = False
        self.get_logger().warn(f"torque {'ON (hold here)' if on else 'OFF: servos limp'}: {sent}/{len(ids)} servos")

    def _publish_joint_states(self):
        with self.lock:
            items = sorted(self.commanded.items())
        m = JointState()
        m.header.stamp = self._stamp()
        m.header.frame_id = "base_footprint"
        m.name = [self.table.name(i) for i, _ in items]
        m.position = [self.table.pulse_to_rad(i, p) for i, p in items]
        self.pub_js.publish(m)

    # ---- bus worker: health and (optionally) position reads between commands ----
    def _bus_worker(self):
        ids = self.table.ids()
        hp = float(self.get_parameter("health_period").value)
        rate = float(self.get_parameter("cycle_reads_per_s").value)
        next_h = time.monotonic()
        next_r = time.monotonic()
        kh = kr = 0
        while not self._stop.is_set():
            now = time.monotonic()
            did = False
            if hp > 0 and now >= next_h:
                sid = ids[kh % len(ids)]
                kh += 1
                temp = self.board.read(sid, "temperature", self.timeout)
                volt = self.board.read(sid, "voltage", self.timeout)
                with self.lock:
                    self.health[sid] = {"temp": temp, "voltage": volt, "t": time.monotonic()}
                    if temp is None and volt is None:
                        self.missing.add(sid)
                    else:
                        self.missing.discard(sid)
                next_h = max(next_h + hp, now)
                did = True
            if self.limp:
                lr = float(self.get_parameter("limp_reads_per_s").value)
                sid = ids[kr % len(ids)]
                kr += 1
                if sid not in self.missing:
                    v = self.board.read(sid, "position", self.timeout)
                    if v is not None:
                        with self.lock:
                            if self.limp:
                                self.commanded[sid] = int(v)
                time.sleep(max(0.0, 1.0 / lr - (time.monotonic() - now)))
                continue
            if self.mode == "cycle" and rate > 0 and now >= next_r:
                sid = ids[kr % len(ids)]
                kr += 1
                # servos that do not answer (health reads retry them) would cost a read timeout each round
                v = None if sid in self.missing else self.board.read(sid, "position", self.timeout)
                if v is not None:
                    m = JointState()
                    m.header.stamp = self._stamp()
                    m.name = [self.table.name(sid)]
                    m.position = [self.table.pulse_to_rad(sid, v)]
                    self.pub_meas.publish(m)
                next_r = max(next_r + 1.0 / rate, now)
                did = True
            if not did:
                time.sleep(0.002)

    # ---- services ----
    def _init_finish(self, req, res):
        res.success = True
        return res

    def _get_state(self, req, res):
        from ros_robot_controller_msgs.msg import BusServoState
        out = []
        r = lambda sid, what: self.board.read(sid, what, self.timeout)      # noqa: E731
        for c in req.cmd:
            s = BusServoState()
            sid = int(c.id)
            if c.get_id:
                v = r(sid, "id")
                if v is not None:
                    s.present_id = [int(v)]
                    sid = int(v)
            if c.get_position:
                v = r(sid, "position")
                if v is not None:
                    s.position = [max(0, int(v))]
            if c.get_offset:
                v = r(sid, "offset")
                if v is not None:
                    s.offset = [int(v)]
            if c.get_voltage:
                v = r(sid, "voltage")
                if v is not None:
                    s.voltage = [int(v)]
            if c.get_temperature:
                v = r(sid, "temperature")
                if v is not None:
                    s.temperature = [int(v)]
            if c.get_position_limit:
                v = r(sid, "position_limit")
                if v is not None:
                    s.position_limit = [int(x) for x in v]
            if c.get_voltage_limit:
                v = r(sid, "voltage_limit")
                if v is not None:
                    s.voltage_limit = [int(x) for x in v]
            if c.get_max_temperature_limit:
                v = r(sid, "temperature_limit")
                if v is not None:
                    s.max_temperature_limit = [int(v)]
            if c.get_torque_state:
                v = r(sid, "torque")
                if v is not None:
                    s.enable_torque = [int(v)]
            out.append(s)
        res.state = out
        res.success = True
        return res

    # ---- diagnostics ----
    def _publish_diagnostics(self):
        c = self.board.counters()
        imu_hz, self.imu_count = self.imu_count, 0
        with self.lock:
            missing = sorted(self.missing)
            health = dict(self.health)
        hot = {i: h["temp"] for i, h in health.items() if h["temp"] is not None and h["temp"] >= self.get_parameter("temp_warn").value}
        low = {i: h["voltage"] for i, h in health.items()
               if h["voltage"] is not None and h["voltage"] < self.get_parameter("servo_voltage_warn").value}
        st = DiagnosticStatus(name="rsp_hw: board", hardware_id=str(self.get_parameter("device").value))
        problems = []
        if self.board.port_error:
            problems.append(self.board.port_error)
        if imu_hz == 0:
            problems.append("no IMU frames")
        if missing:
            problems.append(f"no answer from servos {missing}")
        if hot:
            problems.append(f"hot servos {hot}")
        if low:
            problems.append(f"low servo voltage {low}")
        if self.battery is not None and self.battery < self.get_parameter("battery_warn").value:
            problems.append(f"battery {self.battery} mV")
        st.level = DiagnosticStatus.ERROR if (self.board.port_error or imu_hz == 0) else \
            DiagnosticStatus.WARN if problems else DiagnosticStatus.OK
        st.message = "; ".join(problems) or "ok"
        kv = {"imu_hz": imu_hz, "battery_mv": self.battery, **c}
        kv.update({f"servo_{i}_temp": h["temp"] for i, h in sorted(health.items())})
        kv.update({f"servo_{i}_mv": h["voltage"] for i, h in sorted(health.items())})
        st.values = [KeyValue(key=str(k), value=str(v)) for k, v in kv.items()]
        a = DiagnosticArray()
        a.header.stamp = self._stamp()
        a.status = [st]
        self.pub_diag.publish(a)

    def close(self):
        self._stop.set()
        self._worker.join(timeout=1.0)
        self.board.close()


def main():
    rclpy.init()
    node = HwNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
