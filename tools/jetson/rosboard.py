#!/usr/bin/env python3
"""RosBoard: stands in for the SDK Board (ros_robot_controller_sdk) inside choi's rospider-rl deploy scripts,
talking to rsp_hw over ROS instead of opening /dev/rrc. rsp_hw keeps the board the whole time, so nothing is
handed over, nothing goes limp in between, and the web page stays up. Used by choi_ros.py (and weld_ros.py).

What it does for the SDK Board calls the scripts make (weld_run.py, turn_run.py, stand.py, unload.py reads):
  bus_servo_set_position(dur, [(id, pulse)])  -> /servo_controller (ServosPosition, pulse), straight to
                                                 rsp_hw (not through servo_bridge and its step limit)
  bus_servo_read_* (position, vin, temp, offset, torque, id) -> /ros_robot_controller/bus_servo/get_state
  get_imu() -> /ros_robot_controller/imu_raw (board frame), back in the SDK's units (g, deg/s).
      imu_queue=True hands each frame out once and None in between, like the SDK's 1-slot queue
      (turn_run.py's gyro integrator polls at ~300 Hz and expects that).
  get_battery() -> /ros_robot_controller/battery
  bus_servo_enable_torque(id, release): rsp_hw only switches all servos at once (/rsp/hw/torque).
      Holding is implicit (every move holds). A release goes out only once all 18 leg ids have been asked
      to let go (sit + release at the end); an arm-only release is skipped, the arm keeps holding.
      So a script that ends standing with torque held (turn_run --end stand, weld_run --stay-standing) does so.
Safety:
  - the page's emergency stop (/rsp/stop, /rsp/arm/stop) interrupts the script (SIGINT via interrupt_main) and
    from then on only "laser off" goes out: no sitting down, no torque release. The robot holds where it is.
  - before anything is sent it listens to /servo_controller for 1.5 s; if the walk or the arm is still
    commanding the servos it refuses (stop walking / press 기본자세 first). allow_busy skips this. After the
    start, another program commanding the servos stops the script the same way as the e-stop.
  - writing ids/offsets/limits to the servos (calibration) is refused; use unload.py on the board directly.
"""
from __future__ import annotations

import _thread
import collections
import threading
import time

GRAVITY = 9.80665
LEG_IDS = frozenset(range(1, 19))


class RosBoard:
    def __init__(self, laser_id=None, laser_off=None, settle_s=1.5, allow_busy=False, imu_queue=False,
                 node_name="rsp_weld_board"):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Bool, UInt16
        from servo_controller_msgs.msg import ServosPosition, ServoPosition
        from ros_robot_controller_msgs.srv import GetBusServoState
        from ros_robot_controller_msgs.msg import GetBusServoCmd

        if not rclpy.ok():
            # keep Ctrl+C for weld_run.py: rclpy's own handler would shut ROS down before "laser off" goes out
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self._rclpy = rclpy
        self.SP, self.S, self.Cmd, self.Bool = ServosPosition, ServoPosition, GetBusServoCmd, Bool
        self.node_name = node_name
        self.imu_queue = imu_queue             # True: get_imu() hands each frame out once, like the SDK's 1-slot queue
        self.imu_new = False
        self.n = Node(node_name)
        self.pub = self.n.create_publisher(ServosPosition, "/servo_controller", 10)
        self.pub_torque = self.n.create_publisher(Bool, "/rsp/hw/torque", 10)
        self.srv = self.n.create_client(GetBusServoState, "/ros_robot_controller/bus_servo/get_state")
        self.GBS = GetBusServoState
        self.imu = None
        self.battery = None
        self.foreign = 0                       # /servo_controller messages not sent by us
        self.sent = 0
        self.published = 0
        self.mine = collections.deque(maxlen=256)   # signatures of what we sent, to tell our echo from others
        self.watching = False                  # after the start check: anyone else commanding = stop
        self.stopped = False
        self.released = set()
        self.laser_id, self.laser_off = laser_id, laser_off
        self.lock = threading.Lock()
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.n.create_subscription(Imu, "/ros_robot_controller/imu_raw", self._on_imu, be)
        self.n.create_subscription(UInt16, "/ros_robot_controller/battery", lambda m: setattr(self, "battery", int(m.data)), 10)
        self.n.create_subscription(ServosPosition, "/servo_controller", self._on_servo, 10)
        for t in ("/rsp/stop", "/rsp/arm/stop"):
            self.n.create_subscription(Bool, t, self._on_stop, 10)
        self.ex = MultiThreadedExecutor(num_threads=3)
        self.ex.add_node(self.n)
        threading.Thread(target=self.ex.spin, daemon=True).start()
        self._check_ready(settle_s, allow_busy)

    # ---- start-up checks ----
    def _check_ready(self, settle_s, allow_busy):
        t0 = time.time()
        while time.time() - t0 < 5.0:
            subs = [i.node_name for i in self.n.get_subscriptions_info_by_topic("/servo_controller")]
            driver = [s for s in subs if s != self.node_name and "rosbag" not in s and "recorder" not in s]
            if driver and self.srv.service_is_ready():
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("rsp_hw (board driver) not found: no /servo_controller subscriber or get_state "
                               "service. Is the rsp container running?")
        time.sleep(settle_s)
        if self.foreign and not allow_busy:
            raise RuntimeError(f"/servo_controller is busy ({self.foreign} commands in {settle_s:.1f} s from the "
                               f"walk or the arm). Stop walking / press 기본자세 and wait, then run again.")
        if self.imu is None:
            print("[rosboard] warning: no IMU frames yet", flush=True)
        self.watching = not allow_busy

    def _on_imu(self, m):
        a, w = m.linear_acceleration, m.angular_velocity
        d = 180.0 / 3.141592653589793
        self.imu = (a.x / GRAVITY, a.y / GRAVITY, a.z / GRAVITY, w.x * d, w.y * d, w.z * d)
        self.imu_new = True

    @staticmethod
    def _sig(duration, pairs):
        return (round(float(duration), 4), tuple((int(i), int(round(float(p)))) for i, p in pairs))

    def _on_servo(self, m):
        sig = self._sig(m.duration, [(sp.id, sp.position) for sp in m.position])
        with self.lock:
            if sig in self.mine:
                self.mine.remove(sig)          # our own message coming back
                return
            self.foreign += 1
            hit = self.watching and not self.stopped
            if hit:
                self.stopped = True
        if hit:
            print("\n[rosboard] another program (walk / arm / page button) commanded the servos: script stopped, "
                  "nothing more goes out from here", flush=True)
            _thread.interrupt_main()

    def _on_stop(self, m):
        if m.data and not self.stopped:
            self.stopped = True
            print("\n[rosboard] EMERGENCY STOP from the page: holding here, only the laser goes off", flush=True)
            _thread.interrupt_main()

    # ---- SDK Board interface used by weld_run.py ----
    def enable_reception(self, *_):
        pass

    def bus_servo_set_position(self, duration, pairs):
        pairs = [(int(i), float(p)) for i, p in pairs]
        if self.stopped:
            pairs = [(i, p) for i, p in pairs if i == self.laser_id and p == self.laser_off]
            if not pairs:
                return
        m = self.SP()
        m.duration, m.position_unit = float(duration), "pulse"
        m.position = [self.S(id=i, position=p) for i, p in pairs]
        with self.lock:
            self.sent += 1
            self.published += 1
            self.mine.append(self._sig(duration, pairs))
            self.released.difference_update(i for i, _ in pairs)
        self.pub.publish(m)

    def bus_servo_enable_torque(self, sid, release):
        """SDK: True = let go (0x0B), False = hold."""
        if not release:
            return                              # every move holds; rsp_hw has no per-servo hold
        if self.stopped:
            return
        with self.lock:
            self.released.add(int(sid))
            all_legs = LEG_IDS <= self.released
        if all_legs:
            self.pub_torque.publish(self.Bool(data=False))
            print("[rosboard] legs released -> all servos torque off (rsp_hw /rsp/hw/torque)", flush=True)
            with self.lock:
                self.released.clear()

    def _read(self, sid, field, out, timeout=1.0):
        req = self.GBS.Request()
        req.cmd = [self.Cmd(id=int(sid), **{field: 1})]
        f = self.srv.call_async(req)
        t0 = time.time()
        while not f.done() and time.time() - t0 < timeout:
            time.sleep(0.002)
        if not f.done():
            return None
        r = f.result()
        if not r.success or not r.state:
            return None
        v = list(getattr(r.state[0], out))
        return v if v else None

    def bus_servo_read_position(self, sid):
        return self._read(sid, "get_position", "position")

    def bus_servo_read_vin(self, sid):
        return self._read(sid, "get_voltage", "voltage")

    def bus_servo_read_temp(self, sid):
        return self._read(sid, "get_temperature", "temperature")

    def bus_servo_read_offset(self, sid):
        return self._read(sid, "get_offset", "offset")

    def bus_servo_read_torque_state(self, sid):
        return self._read(sid, "get_torque_state", "enable_torque")

    def bus_servo_read_id(self, sid=254):
        return self._read(sid, "get_id", "present_id")

    def get_imu(self):
        if self.imu_queue:
            if not self.imu_new:
                return None
            self.imu_new = False
        return self.imu

    def get_battery(self):
        return self.battery

    def settle(self):
        pass

    def _refuse(self, *_a, **_k):
        raise RuntimeError("servo setup writes are not done through rosboard (use unload.py with the board)")

    bus_servo_set_id = bus_servo_set_offset = bus_servo_save_offset = bus_servo_set_temp_limit = _refuse

    def close(self):
        try:
            self.ex.shutdown()
            self.n.destroy_node()
        except Exception:
            pass
