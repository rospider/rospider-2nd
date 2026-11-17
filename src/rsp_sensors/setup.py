from glob import glob

from setuptools import setup

package_name = "rsp_sensors"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "imu_adapter = rsp_sensors.imu_adapter:main",
        "joint_state_adapter = rsp_sensors.joint_state_adapter:main",
        "battery_adapter = rsp_sensors.battery_adapter:main",
        "sensor_monitor = rsp_sensors.sensor_monitor:main",
        "imu_static_calib = rsp_sensors.calib_tools:imu_main",
        "scan_check = rsp_sensors.calib_tools:scan_main",
        "depth_check = rsp_sensors.calib_tools:depth_main",
    ]},
)
