# ROSpider stack for the Jetson (arm64, Ubuntu 22.04, ROS 2 Humble), in its own container so that the
# robot's vendor environment (~/ros2_ws, its services, Python packages) is not touched (12/04, user request).
#
# The vendor drivers (servo board, lidar, IMU, camera) keep running on the Jetson as they are; this
# container runs our nodes and talks to them over DDS on the host network (Fast DDS, ROS_DOMAIN_ID 10,
# as the vendor bringup: docs/jetson/JETSON_SETUP.md). No device is passed into the container, except
# /dev/rrc when our board driver rsp_hw runs in it instead of the vendor's (docker/jetson/run.sh).
#
# Build context (docker/jetson/build.sh puts it together):
#   src/            our packages (rsp_*)
#   vendor_msgs/    servo_controller_msgs and ros_robot_controller_msgs, copied READ-ONLY from the robot's
#                   ~/ros2_ws/src/driver (Hiwonder material: kept out of git, only built here)
FROM ros:humble-ros-base-jammy

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-slam-toolbox \
        ros-humble-robot-localization ros-humble-robot-state-publisher ros-humble-urdf \
        ros-humble-imu-filter-madgwick \
        python3-pip python3-numpy python3-yaml python3-opencv python3-pytest python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*
# the walking policy and the seam model run on onnxruntime (CPU is enough for the 730 -> 18 policy)
# numpy below 2: apt's OpenCV and ROS packages are built against numpy 1
RUN pip3 install --no-cache-dir "numpy<2" onnxruntime==1.18.1

# the vendor's message definitions, so that our nodes can talk to its servo driver
COPY vendor_msgs/ /opt/vendor_ws/src/
RUN . /opt/ros/humble/setup.sh && cd /opt/vendor_ws \
    && colcon build --event-handlers console_direct- 2>&1 | tail -3 && rm -rf build log

# our packages
COPY src/ /opt/rsp_ws/src/
RUN . /opt/ros/humble/setup.sh && . /opt/vendor_ws/install/setup.sh && cd /opt/rsp_ws \
    && colcon build --event-handlers console_direct- 2>&1 | tail -3 && rm -rf build log

ENV ROS_DOMAIN_ID=10 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp
COPY entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
