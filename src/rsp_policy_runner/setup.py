from glob import glob
from setuptools import setup

package_name = "rsp_policy_runner"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["runner = rsp_policy_runner.runner_node:main",
                                      "servo_bridge = rsp_policy_runner.servo_bridge:main",
                                      "front_scan = rsp_policy_runner.front_scan_node:main"]},
)
