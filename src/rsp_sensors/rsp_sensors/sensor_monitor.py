"""ROS 2 node: watches message streams and reports their rate, jitter and age.

  inputs   every stream listed in the parameter `streams`
  outputs  /diagnostics (diagnostic_msgs/DiagnosticArray, 1 Hz): one status per stream
           with `report`, a YAML file with the same numbers after `report_after` s, then exit
           (this is the measurement of "rate and delay of every sensor" on the robot)

Parameter `streams`: list of "name|topic|type|expected_hz", e.g.
"imu|/imu|sensor_msgs/msg/Imu|50". expected_hz 0 = only presence is checked. Other parameters:
tolerance [0.2: allowed relative rate error], timeout [1.0 s without a message = stale],
report [file, empty = run forever], report_after [20 s].

Age = receive time - header stamp, for messages with a header. It contains the driver's delay
only if the driver stamps at measurement time; the vendor IMU is stamped when published.
"""
from __future__ import annotations

import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosidl_runtime_py.utilities import get_message

from .core import RateStats, stream_level


class SensorMonitor(Node):
    def __init__(self):
        super().__init__("sensor_monitor")
        p = self.declare_parameter
        p("streams", [""])
        p("tolerance", 0.2)
        p("timeout", 1.0)
        p("report", "")
        p("report_after", 20.0)
        self.streams = {}
        for s in self.get_parameter("streams").value:
            if not s:
                continue
            name, topic, typ, hz = [v.strip() for v in s.split("|")]
            st = {"topic": topic, "type": typ, "expected_hz": float(hz), "stats": RateStats(), "frame": ""}
            self.streams[name] = st
            self.create_subscription(get_message(typ), topic, lambda m, st=st: self._on(st, m), qos_profile_sensor_data)
        self.pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.t0 = self._now()
        self.create_timer(1.0, self._tick)
        self.get_logger().info(f"watching {[s['topic'] for s in self.streams.values()]}")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on(self, st, m):
        stamp = None
        h = getattr(m, "header", None)
        if h is not None:
            st["frame"] = h.frame_id
            ns = Time.from_msg(h.stamp).nanoseconds
            stamp = ns * 1e-9 if ns else None
        st["stats"].add(self._now(), stamp)

    def _summaries(self):
        now = self._now()
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        for name, st in self.streams.items():
            s = st["stats"].summary(now)
            level, text = stream_level(s, st["expected_hz"], g("tolerance"), g("timeout"))
            yield name, st, s, level, text

    def _tick(self):
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        report = {}
        for name, st, s, level, text in self._summaries():
            d = DiagnosticStatus(level=bytes([level]), name=f"rsp_sensors: {name}", message=text, hardware_id=st["topic"])
            d.values = [KeyValue(key=k, value="" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v))
                        for k, v in {**s, "frame_id": st["frame"], "expected_hz": st["expected_hz"]}.items()]
            arr.status.append(d)
            report[name] = {"topic": st["topic"], "type": st["type"], "frame_id": st["frame"],
                            "expected_hz": st["expected_hz"], "status": text, **s}
        self.pub.publish(arr)
        out = self.get_parameter("report").value
        if out and self._now() - self.t0 >= self.get_parameter("report_after").value:
            with open(out, "w") as f:
                yaml.safe_dump(report, f, sort_keys=False)
            self.get_logger().info(f"report written: {out}")
            raise SystemExit


def main():
    rclpy.init()
    node = SensorMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
