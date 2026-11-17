"""ROS 2 node: battery voltage of the controller board -> sensor_msgs/BatteryState.

  input    battery_in (std_msgs/UInt16, millivolts: the vendor's /ros_robot_controller/battery)
  output   battery (sensor_msgs/BatteryState: voltage [V], percentage 0..1 linear in voltage)

Parameters: cells, cell_empty_v, cell_full_v, design_capacity_ah, low_fraction (a warning is
logged below it). No current sensor exists on the board: current and charge are NaN.
"""
from __future__ import annotations

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import BatteryState
from std_msgs.msg import UInt16

from .core import battery_fraction


class BatteryAdapter(Node):
    def __init__(self):
        super().__init__("battery_adapter")
        p = self.declare_parameter
        p("cells", 3)
        p("cell_empty_v", 3.3)
        p("cell_full_v", 4.2)
        p("design_capacity_ah", float("nan"))
        p("low_fraction", 0.2)
        self.pub = self.create_publisher(BatteryState, "battery", 10)
        self.create_subscription(UInt16, "battery_in", self._on, 10)

    def _on(self, m: UInt16):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        v, cells = m.data / 1000.0, int(g("cells"))
        out = BatteryState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.voltage = v
        out.current = out.charge = out.capacity = out.temperature = math.nan
        out.design_capacity = float(g("design_capacity_ah"))
        out.percentage = battery_fraction(v, cells * g("cell_empty_v"), cells * g("cell_full_v"))
        out.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
        out.power_supply_health = BatteryState.POWER_SUPPLY_HEALTH_UNKNOWN
        out.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LIPO
        out.present = True
        if out.percentage < g("low_fraction"):
            self.get_logger().warn(f"battery low: {v:.2f} V", throttle_duration_sec=30.0)
        self.pub.publish(out)


def main():
    rclpy.init()
    node = BatteryAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
