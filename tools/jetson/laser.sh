#!/usr/bin/env bash
# Laser end effector on / off / status, through our board driver in the running `rsp` container.
#   tools/jetson/laser.sh on     [ssh target]   gripper (ID 24) to on_pulse: holds the pointer button down
#   tools/jetson/laser.sh off    [ssh target]   gripper to off_pulse: clear of the button
#   tools/jetson/laser.sh status [ssh target]   reads the position and says ON / OFF / UNSURE
#
# The values are hardware.yaml laser_pulses (measured 2026-12-11, docs/jetson/SERVO_MAP.md). The pointer is
# lit only while its button is held down, so the measured position decides the state:
#   position <= lit_max   ON      (the jaw is on the button: it stops at 33)
#   position >= dark_min  OFF     (the jaw first touches the button at 36)
#   between               UNSURE  (touching or almost: lit or not is not known)
# Needs drive mode (docker/jetson/run.sh drive): in view mode the driver is read-only and the gripper does not move.
# While ON the servo pushes on the button all the time: the temperature is printed; turn it off when not needed.
set -uo pipefail
CMD="${1:-status}"
J="${2:-ubuntu@100.109.14.82}"
HW="$(dirname "$0")/../../src/rsp_description/config/hardware.yaml"
read -r ID ON OFF LIT DARK < <(python3 -c "
import yaml; d = yaml.safe_load(open('$HW'))['laser_pulses']
print(d['id'], d['on_pulse'], d['off_pulse'], d['lit_max'], d['dark_min'])") || { echo "no laser_pulses in $HW"; exit 1; }

case "$CMD" in
  on) TARGET=$ON ;;
  off) TARGET=$OFF ;;
  status) TARGET="" ;;
  *) echo "usage: $0 on|off|status [ssh target]"; exit 2 ;;
esac

ssh "$J" "docker exec rsp bash -c '
  source /opt/ros/humble/setup.bash; source /opt/vendor_ws/install/setup.bash; source /opt/rsp_ws/install/setup.bash
  if [ -n \"$TARGET\" ]; then
    timeout 8 ros2 topic pub --times 1 -w 1 /servo_controller servo_controller_msgs/msg/ServosPosition \
      \"{duration: 0.4, position_unit: pulse, position: [{id: $ID, position: $TARGET.0}]}\" >/dev/null 2>&1
    sleep 1.2
  fi
  timeout 10 ros2 service call /ros_robot_controller/bus_servo/get_state ros_robot_controller_msgs/srv/GetBusServoState \
    \"{cmd: [{id: $ID, get_position: 1, get_temperature: 1}]}\" 2>/dev/null'" \
| python3 -c "
import re, sys
s = sys.stdin.read()
p = re.search(r'position=\[(-?\d+)\]', s); t = re.search(r'temperature=\[(\d+)\]', s)
if not p:
    print('no answer from the gripper servo (is the rsp container running?)'); sys.exit(1)
p = int(p.group(1)); t = int(t.group(1)) if t else None
state = 'ON  (button held down)' if p <= $LIT else 'OFF (clear of the button)' if p >= $DARK else 'UNSURE (touching the button or almost)'
want = {'on': 'ON', 'off': 'OFF'}.get('$CMD')
print(f'laser {state}: gripper ID $ID at {p} (on $ON / off $OFF), {t} C')
if want and not state.startswith(want):
    print(f'did not reach {want}: drive mode? the jaw blocked?'); sys.exit(1)
if t is not None and t >= 55:
    print('the gripper servo is hot: turn the laser off')
"
