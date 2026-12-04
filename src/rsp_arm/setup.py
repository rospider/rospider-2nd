from glob import glob

from setuptools import setup

package_name = "rsp_arm"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*")),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["arm = rsp_arm.arm_node:main", "seam = rsp_arm.seam_node:main",
                                      "marker = rsp_arm.marker_node:main"]},
)
