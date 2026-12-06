#!/usr/bin/env python3
"""rsp_hw end to end on the PC, against the stand-in board (no robot): ROS container.

  ./rospider shell "colcon build --packages-select rsp_hw && source install/setup.bash && python3 tools/hw_fake_check.py"

Starts fake_board (servo 7 never answers, servo 5 starts at pulse 420), the rsp_hw node on it, and the
leg servo_bridge ARMED with its usual remaps (servo_command -> /servo_controller, joint_states ->
/controller_manager/joint_states). Then checks:
  1. joint_states start from the pulses READ at start-up (servo 5 at 420), not from 500
  2. IMU and battery topics in the vendor's units and rates
  3. the get_state service: a servo that answers, and one that does not (empty fields, no hang)
  4. joint_targets at 18 Hz through servo_bridge -> /servo_controller -> rsp_hw -> the board's servos
  5. ids that are in no servo table are refused; /diagnostics names the missing servo
Output: one line per check, PASS / FAIL, and a summary in data/outputs/hw/fake_check.txt.
"""
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import UInt16

ROOT = Path(__file__).resolve().parents[1]
LINK = "/tmp/rsp_fake_rrc_check"
OUT = ROOT / "data/outputs/hw"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def check(name, ok, detail=""):
    s = f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"
    print(s, flush=True)
    lines.append(s)
    return ok


def main():
    procs = []
    env = dict(os.environ)
    sys.path.insert(0, str(ROOT / "src/rsp_hw"))
    from rsp_hw.fake_board import FakeBoard
    fb = FakeBoard(missing=[7], start_pulses={5: 420}).start()
    try:
        os.unlink(LINK)
    except FileNotFoundError:
        pass
    os.symlink(fb.slave_path, LINK)
    desc = ROOT / "src/rsp_description"
    procs.append(subprocess.Popen(["ros2", "run", "rsp_hw", "hw", "--ros-args", "-p", f"device:={LINK}",
                                   "-p", "read_positions:=cycle"], env=env, start_new_session=True))
    procs.append(subprocess.Popen(
        ["ros2", "run", "rsp_policy_runner", "servo_bridge", "--ros-args", "-p", "armed:=true", "-p", "rate_hz:=18.18",
         "-p", f"servo_map:={desc}/config/servos.yaml", "-p", f"urdf:={desc}/urdf/rospider_walk.urdf",
         "-p", "start_s:=1.0", "-r", "servo_command:=/servo_controller",
         "-r", "joint_states:=/controller_manager/joint_states"], env=env, start_new_session=True))
    rclpy.init()
    n = Node("hw_fake_check")
    got = {"imu": [], "bat": [], "js": None, "meas": 0, "diag": None}
    n.create_subscription(Imu, "/ros_robot_controller/imu_raw", lambda m: got["imu"].append((time.monotonic(), m)), 50)
    n.create_subscription(UInt16, "/ros_robot_controller/battery", lambda m: got["bat"].append(m.data), 5)
    n.create_subscription(JointState, "/controller_manager/joint_states", lambda m: got.__setitem__("js", m), 5)
    n.create_subscription(JointState, "/rsp/hw/joint_states_measured", lambda m: got.__setitem__("meas", got["meas"] + 1), 50)
    from diagnostic_msgs.msg import DiagnosticArray
    n.create_subscription(DiagnosticArray, "/diagnostics", lambda m: got.__setitem__("diag", m), 5)
    from ros_robot_controller_msgs.msg import GetBusServoCmd
    from ros_robot_controller_msgs.srv import GetBusServoState
    from servo_controller_msgs.msg import ServoPosition, ServosPosition
    cli = n.create_client(GetBusServoState, "/ros_robot_controller/bus_servo/get_state")
    tgt = n.create_publisher(JointState, "joint_targets", 10)
    raw = n.create_publisher(ServosPosition, "/servo_controller", 10)

    def spin(sec):
        t = time.monotonic() + sec
        while time.monotonic() < t:
            rclpy.spin_once(n, timeout_sec=0.01)

    try:
        t0 = time.monotonic()
        while got["js"] is None and time.monotonic() - t0 < 20:
            spin(0.1)
        js = got["js"]
        ok = js is not None and "coxa_LF_joint" in js.name
        if ok:
            i = js.name.index("coxa_LF_joint")
            # servos.yaml: coxa_LF id 5, direction -1 -> angle = -(420 - 500) * 0.004189 rad
            want = -(420 - 500) * math.radians(240) / 1000
            ok = abs(js.position[i] - want) < 1e-6 and len(js.name) == 24
        check("1 joint_states start from the read pulses", ok,
              f"{len(js.name) if js else 0} joints, coxa_LF {js.position[js.name.index('coxa_LF_joint')]:.4f} rad" if js else "none")

        got["imu"].clear()
        spin(2.0)
        imu = got["imu"]
        rate = (len(imu) - 1) / (imu[-1][0] - imu[0][0]) if len(imu) > 2 else 0
        az = imu[-1][1].linear_acceleration.z if imu else 0
        check("2 IMU 100 Hz in m/s^2, battery in mV", 80 < rate < 120 and abs(az - 9.81) < 0.2 and got["bat"] and got["bat"][-1] == 11800,
              f"imu {rate:.0f} Hz, az {az:.2f}, battery {got['bat'][-1:]}")

        cli.wait_for_service(timeout_sec=5)
        req = GetBusServoState.Request()
        req.cmd = [GetBusServoCmd(id=5, get_position=1, get_temperature=1, get_voltage=1),
                   GetBusServoCmd(id=7, get_position=1, get_temperature=1, get_voltage=1)]
        t1 = time.monotonic()
        fut = cli.call_async(req)
        while not fut.done() and time.monotonic() - t1 < 5:
            spin(0.01)
        r = fut.result() if fut.done() else None
        ok = r is not None and list(r.state[0].position) == [420] and len(r.state[0].voltage) == 1 \
            and len(r.state[1].position) == 0 and len(r.state[1].temperature) == 0
        check("3 get_state: answering servo filled, silent servo empty", ok,
              f"{(time.monotonic() - t1) * 1000:.0f} ms; id5 {list(r.state[0].position) if r else '-'} "
              f"{list(r.state[0].temperature) if r else '-'} C {list(r.state[0].voltage) if r else '-'} mV; "
              f"id7 {list(r.state[1].position) if r else '-'}")

        names = [f"{p}_{l}_joint" for l in ("LF", "LM", "LR", "RF", "RM", "RR") for p in ("coxa", "femur", "tibla")]
        stance = {"coxa": 0.0, "femur": 0.3, "tibla": -0.6}
        m = JointState()
        m.name = names
        m.position = [stance[nm.split("_")[0]] for nm in names]
        t2 = time.monotonic()
        while time.monotonic() - t2 < 3.0:
            m.header.stamp = n.get_clock().now().to_msg()
            tgt.publish(m)
            spin(0.055)
        sys.path.insert(0, str(ROOT / "src/rsp_policy_runner"))
        from rsp_policy_runner.servo_map import ServoMap
        sm = ServoMap.load(str(desc / "config/servos.yaml"))
        errs = {nm: abs(fb.position(sm.servo_id(nm)) - sm.rad_to_pulse(nm, pos)) for nm, pos in zip(names, m.position)
                if sm.servo_id(nm) != 7}
        moves = [e for e in fb.log if e[1] == "move"]
        dur = moves[-1][2] if moves else None
        check("4 joint_targets -> servo_bridge -> rsp_hw -> board servos", max(errs.values()) <= 1 and dur == 55,
              f"largest error {max(errs.values()):.1f} pulses over 17 servos, {len(moves)} move frames, move time {dur} ms")

        before = len([e for e in fb.log if e[1] == "move"])
        bad = ServosPosition(duration=0.1, position_unit="pulse", position=[ServoPosition(id=40, position=500.0)])
        raw.publish(bad)
        spin(1.5)
        after = len([e for e in fb.log if e[1] == "move"])
        d = got["diag"]
        msg = d.status[0].message if d and d.status else ""
        check("5 unknown id refused; diagnostics name the silent servo", after == before and "[7]" in msg,
              f"diagnostics: {msg!r}; measured joint messages {got['meas']}")
    finally:
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        fb.stop()
        try:
            os.unlink(LINK)
        except OSError:
            pass
        (OUT / "fake_check.txt").write_text("\n".join(lines) + "\n")
        n.destroy_node()
        rclpy.try_shutdown()
    sys.exit(0 if all(s.startswith("PASS") for s in lines) and len(lines) == 5 else 1)


if __name__ == "__main__":
    main()
