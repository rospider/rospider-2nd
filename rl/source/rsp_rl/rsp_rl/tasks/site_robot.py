"""The robot with its arm free (rospider_site.usd) under a walking policy trained on the arm-fixed model.

docs/design/site-plan.md S2. rospider_site.urdf (src/rsp_description/scripts/build_models.py) is the
walking model with joint1..joint5 left revolute; the gripper is fixed. The walking policies (r1 ...)
were trained on rospider_walk (arm fixed in the walking pose). `apply_site_robot(cfg)` puts the site
model in a walking task's config so that the policy sees exactly what it was trained with:

  - actions and every policy observation term that reads joints use the 18 leg joints only, in the
    order of the trained policy (coxa x 6, femur x 6, tibla x 6);
  - the arm is held by its own PD drives at the walking pose (hardware.yaml arm_walk_pulses), to be
    moved later by the arm controller (S6).
"""
from pathlib import Path

import isaaclab.sim as sim_utils
import yaml
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import SceneEntityCfg

from .walk_asset import ARMATURE, DAMPING, EFFORT, STANCE, STIFFNESS, VELOCITY

REPO = Path(__file__).resolve().parents[5]
HW = yaml.safe_load((REPO / "src/rsp_description/config/hardware.yaml").read_text())
USD_PATH = str(REPO / "data/usd/rospider_site.usd")
PULSE_RAD = 3.141592653589793 * 240.0 / 180.0 / 1000.0
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5"]
ARM_WALK = {j: (HW["arm_walk_pulses"][j] - 500) * PULSE_RAD for j in ARM_JOINTS}
LEG_JOINTS = [f"{part}_{leg}_joint" for part in ("coxa", "femur", "tibla") for leg in ("LF", "LM", "LR", "RF", "RM", "RR")]
# arm servos: joint1, 2 HX-35H class; joint3-5 HX-12H (hardware.yaml); held stiffly, moved slowly
ARM_EFFORT = {"joint1": 2.45, "joint2": 2.45, "joint3": 1.18, "joint4": 1.18, "joint5": 1.18}
ARM_STIFFNESS, ARM_DAMPING = 40.0, 1.0
# RSP_ARM_KP / RSP_ARM_KD: the weld runs use sim_weld.py's 100 / 2 (site-plan.md S6) so that the gravity sag
# is the one measured there (8.2: about 1.5-1.8 mm of side bias at 100)
import os as _os  # noqa: E402
ARM_STIFFNESS = float(_os.environ.get("RSP_ARM_KP", ARM_STIFFNESS))
ARM_DAMPING = float(_os.environ.get("RSP_ARM_KD", ARM_DAMPING))

ROSPIDER_SITE_CFG = ArticulationCfg(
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
        pos=(0.0, 0.0, 0.085), joint_pos={**STANCE, **ARM_WALK}, joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=LEG_JOINTS,
            effort_limit_sim=EFFORT, velocity_limit_sim=VELOCITY,
            stiffness=STIFFNESS, damping=DAMPING, armature=ARMATURE),
        "arm": ImplicitActuatorCfg(
            joint_names_expr=ARM_JOINTS,
            effort_limit_sim=ARM_EFFORT, velocity_limit_sim=3.0,
            stiffness=ARM_STIFFNESS, damping=ARM_DAMPING, armature=ARMATURE),
    },
)


def apply_site_robot(cfg):
    """cfg: a walking task's env cfg (Play). Swaps in the site model and keeps the policy's view to the legs."""
    cfg.scene.robot = ROSPIDER_SITE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)
    # actions: the leg joints in the policy's order
    act = cfg.actions.joint_pos
    act.joint_names = LEG_JOINTS
    if hasattr(act, "preserve_order"):
        act.preserve_order = True
    # every observation term (policy and critic) that reads joints: legs only
    for group_name in ("policy", "critic"):
        group = getattr(cfg.observations, group_name, None)
        if group is None:
            continue
        for name in list(vars(group)):
            term = getattr(group, name)
            func = getattr(term, "func", None)
            if func is None:
                continue
            fname = getattr(func, "__name__", type(func).__name__)
            if "joint" in fname or "joint" in name:
                term.params = dict(term.params or {})
                ac = term.params.get("asset_cfg")
                if ac is None or ac.joint_names in (None, ".*", [".*"]):
                    term.params["asset_cfg"] = legs
    # events and rewards that act on all joints by default: legs only (the arm keeps its pose)
    for mgr in ("events", "rewards"):
        group = getattr(cfg, mgr, None)
        if group is None:
            continue
        for name in list(vars(group)):
            term = getattr(group, name)
            if term is None or not hasattr(term, "params"):
                continue
            ac = (term.params or {}).get("asset_cfg")
            if ac is not None and getattr(ac, "name", "") == "robot" and ac.joint_names in (".*_joint", [".*_joint"]):
                term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True,
                                                          body_names=ac.body_names)
            elif ac is not None and getattr(ac, "name", "") == "robot" and ac.joint_names is None and "joint" in name:
                term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)
    return cfg
