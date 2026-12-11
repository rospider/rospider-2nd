"""Articulation config for rospider_walk.usd (src/rsp_description, docs/ARCHITECTURE.md decision 11).

Values and where they come from (stance test: rl/scripts/stance_test.py, 2026-11-08):
  stance       official 70 mm stance from config/hardware.yaml. Standing on flat ground the
               base_link origin settles at 77.2 mm (model: 77.3 mm), 68.2 mm above the mean
               foot centre, peak joint torque 0.52 N.m with kp 100.
  drive type   force. The Isaac Sim 5.1 URDF importer writes acceleration drives, which
               multiply kp by the joint-space inertia: with them the femurs sat at the 2.45
               N.m limit even with the base fixed in the air (gravity needs 0.07 N.m).
  kp, kd       100, 2 (donghee r43 final). With force drives 40-150 all stand; kp 100 holds
               the stance within 0.006 rad.
  armature     0.01. 0.03 was needed only because of the acceleration drives.
  effort       2.45 N.m (HX-35H continuous), velocity 5.82 rad/s.
  spawn        root (base_link) at 0.085 m: feet 8 mm above the ground.
"""
import os
from pathlib import Path

import isaaclab.sim as sim_utils
import yaml
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

REPO = Path(__file__).resolve().parents[5]
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
# RSP_WALK_USD picks another walking model under data/usd (12/11: rospider_walk2.usd = laser tool v18, arm in
# hardware.yaml arm_walk2_pulses). Default: rospider_walk.usd, the model r1 and r1n were trained on.
USD_PATH = str(REPO / "data/usd" / os.environ.get("RSP_WALK_USD", "rospider_walk.usd"))

STANCE = {k: float(v) for k, v in HW["stance"].items()}
BASE_ABOVE_FEET = 0.068   # base_link origin above the mean foot centre in the stance [m]
EFFORT = 2.45
VELOCITY = 5.82
STIFFNESS = 100.0
DAMPING = 2.0
ARMATURE = 0.01

ROSPIDER_WALK_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False,
            linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=1000.0, max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=16, solver_velocity_iteration_count=2),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.085), joint_pos=STANCE, joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_joint"],
            effort_limit_sim=EFFORT, velocity_limit_sim=VELOCITY,
            stiffness=STIFFNESS, damping=DAMPING, armature=ARMATURE),
    },
)
