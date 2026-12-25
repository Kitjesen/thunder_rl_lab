"""Thunder CTS+MoE configuration using the pinned Go2 lab3.0 vendored runner interfaces."""
from isaaclab.utils import configclass
from rsl_rl.moe_cts.config import (
    MoeCtsSymmetryCfg,
    RslRlMoeCtsActorCriticCfg,
    RslRlMoeCtsAlgorithmCfg,
    RslRlMoeCtsRunnerCfg,
)
from rsl_rl.utils.robogauge_evaluator import RoboGaugeEvaluatorCfg

from .config import (
    ENTROPY_COEF,
    EXPERIMENT_NAME,
    MIN_LEARNING_RATE,
    MIN_POLICY_STD,
    MIRROR_LOSS_COEF,
    MIRROR_LOSS_L1_SCALE,
    STUDENT_DISTILL_TEACHER_RATIO,
    STUDENT_PPO_GRAD_COEF,
    TEACHER_ENV_RATIO,
)


@configclass
class ThunderMoeCtsRunnerCfg(RslRlMoeCtsRunnerCfg):
    class_name = "thunder_lab3.training.runner:ThunderMoeCtsRunner"
    num_steps_per_env = 24
    # Upstream learn() treats this as additional updates. The wrapper requires an explicit budget.
    max_iterations = 0
    clip_actions = None
    clip_rewards = None
    save_interval = 100
    log_interval = 1
    experiment_name = "NEWPOSE_NEWTON3_FRESH"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    robogauge = RoboGaugeEvaluatorCfg(enabled=False)
    newpose_compat = {
        "cumulative_target": 20000,
        "critic_dim": 309,
        "history_layout": "frame_major_current_last",
    }
    policy = RslRlMoeCtsActorCriticCfg(
        init_noise_std=1.,
        noise_std_type="log",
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
        value_loss_coef=1.,
        load_balance_coef=.01,
        use_clipped_value_loss=True,
        clip_param=.2,
        entropy_coef=.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.e-3,
        student_encoder_learning_rate=1.e-3,
        schedule="adaptive",
        gamma=.99,
        lam=.95,
        betas=(.9, .999),
        weight_decay=0.,
        desired_kl=.01,
        max_grad_norm=1.,
        teacher_env_ratio=.75,
        normalize_advantage_per_mini_batch=False,
        # Go2's default mirror mapping has 12 actions and must never reach this 16-action robot.
        symmetry_cfg=None,
    )


@configclass
class ThunderFreshMoeCtsRunnerCfg(ThunderMoeCtsRunnerCfg):
    """Thunder Locomotion v0.0.1 MoE-CTS runner defaults; legacy log-std config is unchanged."""
    experiment_name = EXPERIMENT_NAME
    clip_rewards = 10.0
    save_interval = 500
    max_iterations = 100000

    def __post_init__(self):
        self.policy.noise_std_type = "scalar"
        # Learned from lope_rl_lab: 0.005 keeps scalar action noise std bounded (0.01 diverged to 40+ at 120k),
        # and 50/50 teacher/student doubles blind student rollout data on stairs and obstacles.
        self.algorithm.entropy_coef = ENTROPY_COEF
        self.algorithm.teacher_env_ratio = TEACHER_ENV_RATIO
        self.algorithm.mirror_loss_coef = MIRROR_LOSS_COEF
        self.algorithm.mirror_loss_l1_scale = MIRROR_LOSS_L1_SCALE
        self.algorithm.student_ppo_grad_coef = STUDENT_PPO_GRAD_COEF
        self.algorithm.student_distill_teacher_ratio = STUDENT_DISTILL_TEACHER_RATIO
        self.algorithm.min_policy_std = MIN_POLICY_STD
        self.algorithm.min_learning_rate = MIN_LEARNING_RATE
        self.newpose_compat['cumulative_target'] = 100000
        self.algorithm.symmetry_cfg = MoeCtsSymmetryCfg(
            symmetry_class='thunder_lab3.tasks.thunder.mdp.symmetry:ThunderSymmetry')
