"""Teleop mapping without ROS: a gamepad's sticks or keys -> (vx, vy, wz).

The gamepad layout follows the vendor's joystick node (Hiwonder peripherals/joystick_control.py,
the receiver on the controller board publishes sensor_msgs/Joy on /ros_robot_controller/joy):

  axes    lx 0, ly 1, rx 2, ry 3, r2 4, l2 5, hat_x 6, hat_y 7
  buttons cross 0, circle 1, square 3, triangle 4, l1 6, r1 7, l2 8, r2 9, select 10, start 11
  vendor: forward = ly, left = lx (direction = atan2(lx, ly)), turn left = rx > 0

Ours: the left stick drives (up forward, sideways = sideways step), the right stick's x turns.
The legs walk only while the dead-man button (L1) is held; R1 held = full speed, else
`slow` of it. The ranges are the policy's (cmd_gate limits), so a full stick is the fastest
command the policy was trained on.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class JoyMap:
    ax_vx: int = 1
    ax_vy: int = 0
    ax_wz: int = 2
    deadman: int = 6              # L1
    fast: int = 7                 # R1
    stop: int = 10                # select: latch the stop
    resume: int = 11              # start: release it
    dead_zone: float = 0.10
    vx_fwd: float = 0.18          # m/s at full stick
    vx_back: float = 0.10
    vy: float = 0.08
    wz: float = 0.5               # rad/s
    slow: float = 0.5


def _axis(axes, i: int, dz: float) -> float:
    if i < 0 or i >= len(axes):
        return 0.0
    v = float(axes[i])
    if abs(v) < dz:
        return 0.0
    # rescale so the command starts from 0 at the edge of the dead zone
    s = (abs(v) - dz) / (1.0 - dz)
    return min(s, 1.0) * (1.0 if v > 0 else -1.0)


def _button(buttons, i: int) -> bool:
    return 0 <= i < len(buttons) and bool(buttons[i])


def joy_command(axes, buttons, m: JoyMap) -> tuple[bool, tuple[float, float, float]]:
    """(dead-man held, (vx, vy, wz)). Without the dead-man the command is zero."""
    if not _button(buttons, m.deadman):
        return False, (0.0, 0.0, 0.0)
    k = 1.0 if _button(buttons, m.fast) else m.slow
    x = _axis(axes, m.ax_vx, m.dead_zone)
    vx = k * x * (m.vx_fwd if x > 0 else m.vx_back)
    return True, (vx, k * _axis(axes, m.ax_vy, m.dead_zone) * m.vy, k * _axis(axes, m.ax_wz, m.dead_zone) * m.wz)


@dataclass
class StopLatch:
    """select latches a stop, start releases it; a button counts on its press, not while held."""
    stop_button: int
    resume_button: int
    stopped: bool = False
    _prev: tuple = ()

    def update(self, buttons) -> bool | None:
        """Returns True / False when the state changed, None otherwise."""
        pressed = lambda i: _button(buttons, i) and not _button(self._prev, i)  # noqa: E731
        changed = None
        if pressed(self.stop_button) and not self.stopped:
            self.stopped, changed = True, True
        elif pressed(self.resume_button) and self.stopped:
            self.stopped, changed = False, False
        self._prev = tuple(buttons)
        return changed


# keyboard, WASD (12/04, user request). Two modes:
#   hold (default): the robot moves while a key is held and stops when it is let go. A terminal gives no
#   "key up": a key counts as held while its auto-repeat keeps coming (hold_s after the last one).
#     w / s  forward / backward      a / d  turn left / right      q / e  step left / right
#     1 2 3  speed (40 / 70 / 100 % of the policy's range)        space  stop now
#   step: every press changes the command by one step and it stays (the old key_teleop, WASD layout).
KEY_DIRS = {"w": (1.0, 0.0, 0.0), "s": (-1.0, 0.0, 0.0), "a": (0.0, 0.0, 1.0), "d": (0.0, 0.0, -1.0),
            "q": (0.0, 1.0, 0.0), "e": (0.0, -1.0, 0.0)}
KEY_STEPS = {"w": (0.03, 0.0, 0.0), "s": (-0.03, 0.0, 0.0), "a": (0.0, 0.0, 0.1), "d": (0.0, 0.0, -0.1),
             "q": (0.0, 0.02, 0.0), "e": (0.0, -0.02, 0.0)}
LEVELS = {"1": 0.4, "2": 0.7, "3": 1.0}


def _clip(v, limits):
    lo, hi, vy, wz = limits
    return (round(min(max(v[0], lo), hi), 3), round(min(max(v[1], -vy), vy), 3), round(min(max(v[2], -wz), wz), 3))


def key_command(cmd, key: str, limits) -> tuple[float, float, float]:
    """step mode: next command after a key. limits = (vx min, vx max, |vy|, |wz|)."""
    key = key.lower()
    if key == " ":
        return (0.0, 0.0, 0.0)
    step = KEY_STEPS.get(key)
    if step is None:
        return tuple(cmd)
    return _clip([c + s_ for c, s_ in zip(cmd, step)], limits)


def hold_command(last_seen: dict, now: float, level: float, limits, hold_s: float = 0.6) -> tuple[float, float, float]:
    """hold mode: the command from the keys seen within hold_s (key -> time of its last press or repeat).
    Opposite keys cancel. Full speed = the policy's limit in that direction x level."""
    lo, hi, vy, wz = limits
    d = [0.0, 0.0, 0.0]
    for k, t in last_seen.items():
        if now - t <= hold_s and k in KEY_DIRS:
            d = [a + b for a, b in zip(d, KEY_DIRS[k])]
    d = [max(-1.0, min(1.0, v)) for v in d]
    v = (level * (d[0] * hi if d[0] > 0 else -d[0] * lo), level * d[1] * vy, level * d[2] * wz)
    return _clip(v, limits)
