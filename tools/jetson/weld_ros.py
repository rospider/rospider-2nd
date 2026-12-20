#!/usr/bin/env python3
"""Run choi's weld_run.py (rospider-rl rl/deploy) through our board driver instead of opening /dev/rrc.

    python3 weld_ros.py [--deploy DIR] [--allow-busy] -- <weld_run.py arguments>

On the Jetson host, next to the running rsp container (host network, ROS_DOMAIN_ID 10), robot standing in
기본자세 (not walking):
    source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10
    python3 weld_ros.py --deploy ~/deploy -- --policy policy/weld_A.npz --ik-only ... --armed --stay-standing
Checked against rsp_hw on its fake board (tools/jetson/test/weld_ros_fake.sh): moves, reads (6 ms each),
IMU, all-off at the end of --sit-now, the busy refusal, and the page's e-stop freezing --sit-now midway.

weld_run.py opens the controller board itself, so until now the rsp container (whose rsp_hw holds the
board, and which also serves the web page) had to go down first. Here weld_run.py runs unchanged: its
board object is swapped for RosBoard, which speaks to rsp_hw over ROS. rsp_hw keeps the board the whole
time, so nothing is handed over and nothing goes limp in between, and the page stays up.

RosBoard does what weld_run.py asks of the SDK Board:
  bus_servo_set_position(dur, [(id, pulse)])  -> /servo_controller (ServosPosition, pulse), straight to
                                                 rsp_hw (not through servo_bridge and its step limit)
  bus_servo_read_* (position, vin, temp, offset, torque) -> rsp_hw's /ros_robot_controller/bus_servo/get_state
  get_imu() -> /ros_robot_controller/imu_raw, back in the SDK's units (g, deg/s)
  get_battery() -> /ros_robot_controller/battery
  bus_servo_enable_torque(id, release): rsp_hw only switches all servos at once (/rsp/hw/torque).
      Holding is implicit (every move holds). A release goes out only once all 18 leg ids have been asked
      to let go (weld_run's end after sitting); an arm-only release is skipped, the arm keeps holding.
Safety:
  - the page's emergency stop (/rsp/stop, /rsp/arm/stop) interrupts weld_run.py and from then on only
    "laser off" goes out: no sitting down, no torque release. The robot stays where it is, holding.
  - before anything is sent it listens to /servo_controller for 1.5 s; if the walk or the arm is still
    commanding the servos it refuses (stop walking / press 기본자세 first). --allow-busy skips this.
  - writing ids/offsets/limits to the servos (calibration) is refused here; use unload.py on its own.
"""
from __future__ import annotations

import _thread
import collections
import os
import sys
import threading
import time

GRAVITY = 9.80665
LEG_IDS = frozenset(range(1, 19))
DEFAULT_DEPLOY = os.environ.get("WELD_DEPLOY", "/home/ubuntu/deploy")


class RosBoard:
    def __init__(self, laser_id=None, laser_off=None, settle_s=1.5, allow_busy=False):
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
        self.n = Node("rsp_weld_board")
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
            driver = [s for s in subs if s not in ("rsp_weld_board",) and "rosbag" not in s and "recorder" not in s]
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
            print("[weld_ros] warning: no IMU frames yet", flush=True)
        self.watching = not allow_busy

    def _on_imu(self, m):
        a, w = m.linear_acceleration, m.angular_velocity
        d = 180.0 / 3.141592653589793
        self.imu = (a.x / GRAVITY, a.y / GRAVITY, a.z / GRAVITY, w.x * d, w.y * d, w.z * d)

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
            print("\n[weld_ros] another program (walk / arm / page button) commanded the servos: welding stopped, "
                  "nothing more goes out from here", flush=True)
            _thread.interrupt_main()

    def _on_stop(self, m):
        if m.data and not self.stopped:
            self.stopped = True
            print("\n[weld_ros] EMERGENCY STOP from the page: holding here, only the laser goes off", flush=True)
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
            print("[weld_ros] legs released -> all servos torque off (rsp_hw /rsp/hw/torque)", flush=True)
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
        return self.imu

    def get_battery(self):
        return self.battery

    def settle(self):
        pass

    def _refuse(self, *_a, **_k):
        raise RuntimeError("servo setup writes are not done through weld_ros (use unload.py with the board)")

    bus_servo_set_id = bus_servo_set_offset = bus_servo_save_offset = bus_servo_set_temp_limit = _refuse

    def close(self):
        try:
            self.ex.shutdown()
            self.n.destroy_node()
        except Exception:
            pass


def main():
    argv = sys.argv[1:]
    deploy, allow_busy = DEFAULT_DEPLOY, False
    while argv and argv[0] != "--":
        a = argv.pop(0)
        if a == "--deploy":
            deploy = argv.pop(0)
        elif a == "--allow-busy":
            allow_busy = True
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            print(f"unknown option {a} (weld_run options go after --)")
            return 2
    if argv and argv[0] == "--":
        argv.pop(0)
    if "--sim" in argv:
        print("--sim needs no board: run weld_run.py directly")
        return 2
    sys.path.insert(0, deploy)
    os.chdir(deploy)
    import unload as U
    from rsp_deploy import weld as W

    holder = {}

    def open_board(_device):
        try:
            holder["b"] = RosBoard(laser_id=W.LASER["id"], laser_off=W.LASER["off"], allow_busy=allow_busy)
            return holder["b"], None
        except Exception as e:
            return None, f"ROS board: {e}"

    U.open_board = open_board
    U.port_holder = lambda _device: ""          # the board is rsp_hw's on purpose
    import weld_run
    sys.argv = ["weld_run.py"] + argv
    try:
        return weld_run.main()
    finally:
        b = holder.get("b")
        if b is not None:
            b.close()


if __name__ == "__main__":
    sys.exit(main() or 0)
