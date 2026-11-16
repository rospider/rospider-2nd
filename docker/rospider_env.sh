# Shell setup for the ROS environment. Sourced from profile.d and .bashrc.
if [ "${ROSPIDER_ENV:-ros}" = "ros" ]; then
  source /opt/ros/humble/setup.bash
  # Overlay built by colcon in ws/ (see colcon_defaults.yaml).
  [ -f "$HOME/rospider/ws/install/setup.bash" ] && source "$HOME/rospider/ws/install/setup.bash"
fi
