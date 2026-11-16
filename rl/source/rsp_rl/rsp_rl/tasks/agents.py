"""PPO settings for the v1 tasks (rsl-rl 3.0.1 through Isaac Lab 2.3.1).

Changes from rospider-rl's RospiderFlatPPORunnerCfg and why:
  obs_groups       critic gets the "critic" group (privileged, asymmetric actor-critic)
  normalization    actor and critic observations normalised (donghee); rospider-rl had none
  init_noise_std   0.5 (rospider-rl 1.0, donghee 0.25). With the incremental action
                   (0.116 rad x a, clip +-1) std 1.0 is a random full step every 20 ms
  entropy_coef     0.001 (11/08: 0.005 let the noise grow until the policy collapsed)
Network size is the same for both stages so stage 2 loads the stage 1 checkpoint.
"""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class RspFlatV1PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 600
    save_interval = 50
    experiment_name = "rsp_flat_v1"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5, actor_obs_normalization=True, critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu")
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.001,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)


@configclass
class RspStairsV1PPORunnerCfg(RspFlatV1PPORunnerCfg):
    max_iterations = 1000
    experiment_name = "rsp_stairs_v1"


@configclass
class RspFlatV2PPORunnerCfg(RspFlatV1PPORunnerCfg):
    """v2 (walk_v2.py, Spot-based). Spot: init_noise_std 1.0, entropy 0.0025, no
    normalisation, 20000 iterations. Here normalisation stays on (mixed-scale observations,
    5-step history), noise 0.5 because the action scale is 0.5 rad (std 1.0 would be a
    0.5 rad random target on every joint), entropy 0.0025 as Spot."""
    max_iterations = 1500
    experiment_name = "rsp_flat_v2"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.0025,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)


@configclass
class RspStairsV2PPORunnerCfg(RspFlatV2PPORunnerCfg):
    """Entropy 0.0025 -> 0.005 (0.01 grew the std to 0.53 in one round, 11/09): the flat stage ends at noise std 0.02 and 56 mm risers need a
    new motion to be found (the stage starts from a checkpoint reset to std 0.3, set_noise.py)."""
    max_iterations = 1000
    experiment_name = "rsp_stairs_v2"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)


@configclass
class RspFlatV3PPORunnerCfg(RspFlatV2PPORunnerCfg):
    """v3 (walk_v3.py): the policy is a residual on a tripod prior, so a short flat stage."""
    max_iterations = 600
    experiment_name = "rsp_flat_v3"


@configclass
class RspStairsV3PPORunnerCfg(RspStairsV2PPORunnerCfg):
    experiment_name = "rsp_stairs_v3"


@configclass
class RspFlatV3VPPORunnerCfg(RspFlatV3PPORunnerCfg):
    experiment_name = "rsp_flat_v3v"


@configclass
class RspStairsV3VPPORunnerCfg(RspStairsV3PPORunnerCfg):
    experiment_name = "rsp_stairs_v3v"


@configclass
class RspMixedV4PPORunnerCfg(RspStairsV3VPPORunnerCfg):
    """v4 (walk_v4.py): mixed terrain, warm start from a v3V checkpoint. Rounds resume with
    learning_rate 1e-5 (docs/design/stairs-training.md 12.2); at 18 Hz gamma 0.973, lam 0.868."""
    experiment_name = "rsp_mixed_v4"


@configclass
class RspMixedV5PPORunnerCfg(RspMixedV4PPORunnerCfg):
    """v5 (walk_v5.py): continues a v4 checkpoint whose action noise was reset (set_noise.py)."""
    experiment_name = "rsp_mixed_v5"

