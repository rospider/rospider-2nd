"""Tasks defined in this repository on top of rospider-rl's configs.

Registration only needs gymnasium; the config modules are imported by Isaac Lab after
the simulator has started.
"""
import gymnasium as gym

gym.register(
    id="Rsp-Stairs-Directed-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_directed:RspStairsDirectedEnvCfg",
        "rsl_rl_cfg_entry_point": "rospider_rl.agents.rsl_rl_ppo_cfg:RospiderStairsPPORunnerCfg",
    },
)

# v1: new model rospider_walk (docs/design/stairs-training.md)
for _id, _env, _agent in (
    ("Rsp-Flat-v1", "RspFlatV1EnvCfg", "RspFlatV1PPORunnerCfg"),
    ("Rsp-Stairs-v1", "RspStairsV1EnvCfg", "RspStairsV1PPORunnerCfg"),
    ("Rsp-Stairs-v1-Play", "RspStairsV1EnvCfg_PLAY", "RspStairsV1PPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stairs_v1:{_env}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:{_agent}",
        },
    )

# v2: Isaac Lab Spot-based tasks (walk_v2.py), absolute joint position action
for _id, _env, _agent in (
    ("Rsp-Flat-v2", "walk_v2:RspFlatV2EnvCfg", "RspFlatV2PPORunnerCfg"),
    ("Rsp-Flat-v2-Play", "walk_v2:RspFlatV2EnvCfg_PLAY", "RspFlatV2PPORunnerCfg"),
    ("Rsp-Stairs-v2", "stairs_v2:RspStairsV2EnvCfg", "RspStairsV2PPORunnerCfg"),
    ("Rsp-Stairs-v2-Play", "stairs_v2:RspStairsV2EnvCfg_PLAY", "RspStairsV2PPORunnerCfg"),
    ("Rsp-Flat-v3", "walk_v3:RspFlatV3EnvCfg", "RspFlatV3PPORunnerCfg"),
    ("Rsp-Flat-v3-Play", "walk_v3:RspFlatV3EnvCfg_PLAY", "RspFlatV3PPORunnerCfg"),
    ("Rsp-Stairs-v3", "walk_v3:RspStairsV3EnvCfg", "RspStairsV3PPORunnerCfg"),
    ("Rsp-Stairs-v3-Play", "walk_v3:RspStairsV3EnvCfg_PLAY", "RspStairsV3PPORunnerCfg"),
    ("Rsp-Flat-v3V", "walk_v3:RspFlatV3VEnvCfg", "RspFlatV3VPPORunnerCfg"),
    ("Rsp-Flat-v3V-Play", "walk_v3:RspFlatV3VEnvCfg_PLAY", "RspFlatV3VPPORunnerCfg"),
    ("Rsp-Stairs-v3V", "walk_v3:RspStairsV3VEnvCfg", "RspStairsV3VPPORunnerCfg"),
    ("Rsp-Stairs-v3V-Play", "walk_v3:RspStairsV3VEnvCfg_PLAY", "RspStairsV3VPPORunnerCfg"),
    ("Rsp-Mixed-v4", "walk_v4:RspMixedV4EnvCfg", "RspMixedV4PPORunnerCfg"),
    ("Rsp-Mixed-v4-Play", "walk_v4:RspMixedV4EnvCfg_PLAY", "RspMixedV4PPORunnerCfg"),
    ("Rsp-Mixed-v5", "walk_v5:RspMixedV5EnvCfg", "RspMixedV5PPORunnerCfg"),
    ("Rsp-Mixed-v5-Play", "walk_v5:RspMixedV5EnvCfg_PLAY", "RspMixedV5PPORunnerCfg"),
    # from scratch, no gait prior (walk_scratch.py)
    ("Rsp-Scratch-v1", "walk_scratch:RspScratchV1EnvCfg", "RspScratchV1PPORunnerCfg"),
    ("Rsp-Scratch-v1-Play", "walk_scratch:RspScratchV1EnvCfg_PLAY", "RspScratchV1PPORunnerCfg"),
    ("Rsp-Scratch-v2", "walk_scratch:RspScratchV2EnvCfg", "RspScratchV2PPORunnerCfg"),
    ("Rsp-Scratch-v2-Play", "walk_scratch:RspScratchV2EnvCfg_PLAY", "RspScratchV2PPORunnerCfg"),
    ("Rsp-ScratchFlatV-v1", "walk_scratch:RspScratchFlatVEnvCfg", "RspScratchV1PPORunnerCfg"),
    ("Rsp-ScratchFlatV-v1-Play", "walk_scratch:RspScratchFlatVEnvCfg_PLAY", "RspScratchV1PPORunnerCfg"),
    ("Rsp-ScratchMixed-v1", "walk_scratch:RspScratchMixedV1EnvCfg", "RspScratchMixedV1PPORunnerCfg"),
    ("Rsp-ScratchMixed-v1-Play", "walk_scratch:RspScratchMixedV1EnvCfg_PLAY", "RspScratchMixedV1PPORunnerCfg"),
    ("Rsp-ScratchHouse-v1", "walk_scratch:RspScratchHouseV1EnvCfg", "RspScratchHouseV1PPORunnerCfg"),
    ("Rsp-ScratchHouse-v1-Play", "walk_scratch:RspScratchHouseV1EnvCfg_PLAY", "RspScratchHouseV1PPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{_env}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:{_agent}",
        },
    )
