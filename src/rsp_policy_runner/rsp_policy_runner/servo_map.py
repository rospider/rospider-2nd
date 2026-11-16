"""Joint angle [rad] <-> bus-servo pulse for the 18 leg servos, without ROS.

  angle = direction * (pulse - center) * 240 deg / 1000

Source: the official kinematics config (Hiwonder driver/kinematics/kinematics/config.py,
SERVOS: id, center 500, ticks 1000 over 240 deg, direction), the same values the official gait
uses to turn its joint angles into pulses. The earlier rospider repository used them for its
policy runner (local/archive/rospider/ws_official/.../servo_map.py).

Checked offline against this repository (11/10): the official standing pose (action group
`01`, pulses read on 11/05, docs/jetson/JETSON_SETUP.md) converted with this table gives
femur LF +0.82 / RF +0.81 rad and coxa LF +0.25, RF -0.26, RR +0.26 rad. Those are the signs
of the simulator stance (src/rsp_description/config/hardware.yaml: femur +0.76, coxa LF
+0.12, RF -0.12, RR +0.12), which was itself read from the official /joint_states.

Not yet checked on the robot (docs/design/deployment.md):
  - coxa RM (ID 12): config.py says -1, servo_controller.yaml says +1 (the earlier repository
    followed config.py, and so does this table). Its stance angle is 0, so the stance cannot
    tell; check by hand with the torque off.
  - the femur/tibia bundles of LF<->RR and LM<->LR were found swapped on 11/06 and
    reassembled; all 18 IDs must be traced again after reassembly (tools/jetson/trace_servo_ids.py).
"""
from __future__ import annotations

import math

TICKS = 1000
CENTER = 500
RAD_PER_TICK = math.radians(240.0) / TICKS

# joint name (URDF, simulator) -> (servo id, direction); config.py names coxa_joint_LF etc.
LEG_SERVOS: dict[str, tuple[int, int]] = {
    "coxa_LF_joint": (5, -1), "femur_LF_joint": (3, -1), "tibla_LF_joint": (1, -1),
    "coxa_LM_joint": (11, -1), "femur_LM_joint": (9, -1), "tibla_LM_joint": (7, -1),
    "coxa_LR_joint": (17, -1), "femur_LR_joint": (15, -1), "tibla_LR_joint": (13, -1),
    "coxa_RF_joint": (6, -1), "femur_RF_joint": (4, 1), "tibla_RF_joint": (2, 1),
    "coxa_RM_joint": (12, -1), "femur_RM_joint": (10, 1), "tibla_RM_joint": (8, 1),
    "coxa_RR_joint": (18, -1), "femur_RR_joint": (16, 1), "tibla_RR_joint": (14, 1),
}


def rad_to_pulse(joint: str, angle: float) -> int:
    sid, direction = LEG_SERVOS[joint]
    p = CENTER + direction * angle / RAD_PER_TICK
    return int(round(min(max(p, 0), TICKS)))


def pulse_to_rad(joint: str, pulse: float) -> float:
    sid, direction = LEG_SERVOS[joint]
    return direction * (pulse - CENTER) * RAD_PER_TICK


def servo_id(joint: str) -> int:
    return LEG_SERVOS[joint][0]


def angles_from_pulses(pulses_by_id: dict[int, float]) -> dict[str, float]:
    """{servo id: pulse} (e.g. read_servos.py output) -> {joint: rad} for the legs found."""
    out = {}
    for joint, (sid, _) in LEG_SERVOS.items():
        if sid in pulses_by_id:
            out[joint] = pulse_to_rad(joint, pulses_by_id[sid])
    return out


def max_pulse_step(rate_hz: float, velocity: float = 5.82) -> int:
    """Largest pulse change per message at `rate_hz`: what the servo can travel in one tick at
    its top speed [rad/s]. 50 Hz -> 28, 18.18 Hz -> 77. A fixed 30 (the old default, sized for
    50 Hz) caps the joints at 2.28 rad/s at 18 Hz, below the tripod prior's femur peak of 3.14."""
    return int(math.ceil(velocity / rate_hz / RAD_PER_TICK))
