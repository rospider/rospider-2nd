"""Installable as an Isaac Lab extension: $ISAAC_PY -m pip install -e rl/source/rsp_rl"""
from setuptools import find_packages, setup

setup(
    name="rsp_rl",
    version="0.0.1",
    description="ROSpider training layer for Isaac Lab 2.3.1",
    packages=find_packages(),
    python_requires=">=3.11",
    zip_safe=False,
)
