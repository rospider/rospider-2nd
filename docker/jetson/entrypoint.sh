#!/bin/bash
# sources ROS, the vendor messages and our packages, then runs the command
source /opt/ros/humble/setup.bash
source /opt/vendor_ws/install/setup.bash
source /opt/rsp_ws/install/setup.bash
exec "$@"
