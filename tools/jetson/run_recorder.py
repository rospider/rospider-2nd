#!/usr/bin/env python3
"""Records one policy run on the robot: what each stage sent, and where the servos really were.

  python3 run_recorder.py <out.jsonl> [seconds, default 30] [--temps-only]

Lines of JSON, one per message, "t" = seconds since start (monotonic), "k" = kind:
  target    /rsp/joint_targets                          runner output [rad], 18 joints
  preview   /rsp/servo_preview                          bridge output [pulse], same joint order
  cmd       /servo_controller                           what the bridge sent to the vendor stack
  board     /ros_robot_controller/bus_servo/set_position  what the vendor driver wrote to the bus
  read      get_state service, ids 1..18                real servo positions [pulse], about 4 per s
  temps     get_state service, ids 1..18                servo temperatures [deg C], at the start
  imu       /imu                                        vendor IMU (gyro, accel, orientation)
  cmd_vel   /rsp/cmd_vel, battery /ros_robot_controller/battery [mV]
It only subscribes and calls the read service (get_position / get_temperature); it sends no
command. get_voltage and get_torque_state are never requested (the vendor node calls SDK
functions that do not exist for them).
"""
import json
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_robot_controller_msgs.msg import GetBusServoCmd
from ros_robot_controller_msgs.msg import ServosPosition as BoardPositions
from ros_robot_controller_msgs.srv import GetBusServoState
from sensor_msgs.msg import Imu, JointState
from servo_controller_msgs.msg import ServosPosition
from std_msgs.msg import UInt16

IDS = list(range(1, 19))


class Recorder(Node):
    def __init__(self, path, temps_only):
        super().__init__("rsp_run_recorder")
        self.f = open(path, "w")
        self.t0 = time.monotonic()
        self.temps_only = temps_only
        self.done = False
        self.client = self.create_client(GetBusServoState, "/ros_robot_controller/bus_servo/get_state")
        if not temps_only:
            sub = self.create_subscription
            sub(JointState, "/rsp/joint_targets", lambda m: self.w("target", name=list(m.name), pos=list(m.position)), 100)
            sub(JointState, "/rsp/servo_preview", lambda m: self.w("preview", name=list(m.name), pulse=list(m.position)), 100)
            sub(ServosPosition, "/servo_controller", lambda m: self.w(
                "cmd", duration=m.duration, pulse={p.id: p.position for p in m.position}), 100)
            sub(BoardPositions, "/ros_robot_controller/bus_servo/set_position", lambda m: self.w(
                "board", duration=m.duration, pulse={p.id: p.position for p in m.position}), 100)
            sub(Imu, "/imu", self.imu, qos_profile_sensor_data)
            sub(Twist, "/rsp/cmd_vel", lambda m: self.w("cmd_vel", v=[m.linear.x, m.linear.y, m.angular.z]), 10)
            sub(UInt16, "/ros_robot_controller/battery", lambda m: self.w("battery", mv=m.data), 10)
        self.client.wait_for_service(timeout_sec=5.0)
        self.ask("temps")

    def w(self, kind, **data):
        self.f.write(json.dumps({"t": round(time.monotonic() - self.t0, 4), "k": kind, **data}) + "\n")

    def imu(self, m):
        self.w("imu", gyro=[m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z],
               acc=[m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z],
               q=[m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w])

    def ask(self, kind):
        req = GetBusServoState.Request()
        for i in IDS:
            c = GetBusServoCmd(id=i)
            if kind == "temps":
                c.get_temperature = 1
            else:
                c.get_position = 1
            req.cmd.append(c)
        sent = time.monotonic() - self.t0
        self.client.call_async(req).add_done_callback(lambda fut: self.answer(kind, sent, fut))

    def answer(self, kind, sent, fut):
        try:
            states = fut.result().state
            field = "temperature" if kind == "temps" else "position"
            vals = {i: (list(getattr(s, field)) or [None])[0] for i, s in zip(IDS, states)}
            self.w(kind, sent=round(sent, 4), val=vals)
        except Exception as e:  # noqa: BLE001
            self.w(kind + "_error", sent=round(sent, 4), error=repr(e))
        if self.temps_only:
            self.done = True
            return
        self.timer = self.create_timer(0.15, self.again)

    def again(self):
        self.timer.cancel()
        self.ask("read")


def main():
    path = sys.argv[1]
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else 30.0
    rclpy.init()
    node = Recorder(path, "--temps-only" in sys.argv)
    end = time.monotonic() + seconds
    try:
        while rclpy.ok() and time.monotonic() < end and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    node.f.close()


if __name__ == "__main__":
    main()
