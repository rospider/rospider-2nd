# Shell setup for the ROS environment. Sourced from profile.d and .bashrc.
if [ "${ROSPIDER_ENV:-ros}" = "ros" ]; then
  source /opt/ros/humble/setup.bash
  [ -f "$HOME/ws/install/setup.bash" ] && source "$HOME/ws/install/setup.bash"
fi
