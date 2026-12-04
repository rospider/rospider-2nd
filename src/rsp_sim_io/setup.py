from glob import glob
from setuptools import setup

package_name = "rsp_sim_io"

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
    entry_points={"console_scripts": ["fake_robot = rsp_sim_io.fake_robot:main",
                                      "room_replay = rsp_sim_io.room_replay:main",
                                      "sim_bridge = rsp_sim_io.sim_bridge:main",
                                      "sim_camera = rsp_sim_io.sim_camera:main"]},
)
