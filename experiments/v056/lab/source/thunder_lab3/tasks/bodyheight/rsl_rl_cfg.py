"""MoE-CTS runner configuration for Thunder-BodyHeight-v0 (8-expert, 54-D x 10 = 540-D, 310-D critic)."""
from isaaclab.utils import configclass
from rsl_rl.moe_cts.config import (
    MoeCtsSymmetryCfg,
    RslRlMoeCtsActorCriticCfg,
    RslRlMoeCtsAlgorithmCfg,
    RslRlMoeCtsRunnerCfg,
)
from rsl_rl.utils.robogauge_evaluator import RoboGaugeEvaluatorCfg

from .config import (
    BODYHEIGHT_CRITIC_DIM,
    BODYHEIGHT_FRAME_DIM,
    ENTROPY_COEF,
    EXPERIMENT_NAME,
    SYMMETRY_MIRROR_LOSS_COEF,
    TEACHER_ENV_RATIO,
)


@configclass
class ThunderBodyHeightMoeCtsRunnerCfg(RslRlMoeCtsRunnerCfg):
    class_name = "thunder_lab3.training.runner:ThunderMoeCtsRunner"
    num_steps_per_env = 24
    max_iterations = 10000
    clip_actions = None
    clip_rewards = 10.0
    save_interval = 30
    log_interval = 1
    experiment_name = EXPERIMENT_NAME
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    robogauge = RoboGaugeEvaluatorCfg(enabled=False)
    newpose_compat = {
        "cumulative_target": 100000,
        "critic_dim": BODYHEIGHT_CRITIC_DIM,
        "frame_dim": BODYHEIGHT_FRAME_DIM,
        "history_layout": "frame_major_current_last",
    }
    policy = RslRlMoeCtsActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        teacher_encoder_hidden_dims=[512, 256],
        student_encoder_hidden_dims=[512, 256, 256],
        expert_num=8,
        latent_dim=32,
        norm_type="l2norm",
        activation="elu",
    )
    algorithm = RslRlMoeCtsAlgorithmCfg(
        value_loss_coef=1.0,
        load_balance_coef=0.01,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=ENTROPY_COEF,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        student_encoder_learning_rate=0.0,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        desired_kl=0.01,
        max_grad_norm=1.0,
        teacher_env_ratio=TEACHER_ENV_RATIO,
        mirror_loss_coef=SYMMETRY_MIRROR_LOSS_COEF,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=MoeCtsSymmetryCfg(
            symmetry_class="thunder_lab3.tasks.bodyheight.mdp.symmetry:BodyHeightSymmetry",
        ),
    )
