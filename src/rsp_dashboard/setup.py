from glob import glob

from setuptools import setup

package_name = "rsp_dashboard"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/web", glob("web/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="rospider",
    maintainer_email="noreply@example.com",
    description="Control-center web UI for ROSpider",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["dashboard = rsp_dashboard.dashboard_node:main"]},
)
