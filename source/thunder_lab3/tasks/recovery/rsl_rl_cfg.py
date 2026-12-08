"""8-Expert MoE-CTS runner configuration for Thunder-Recovery-v0."""
from isaaclab.utils import configclass
from rsl_rl.moe_cts.config import (
    MoeCtsSymmetryCfg,
    RslRlMoeCtsActorCriticCfg,
    RslRlMoeCtsAlgorithmCfg,
    RslRlMoeCtsRunnerCfg,
)
from rsl_rl.utils.robogauge_evaluator import RoboGaugeEvaluatorCfg

from .config import (
    RECOVERY_CRITIC_DIM,
    RECOVERY_ENTROPY_COEF,
    RECOVERY_EXPERIMENT_NAME,
    RECOVERY_FRAME_DIM,
    RECOVERY_TARGET_UPDATES,
    RECOVERY_TEACHER_ENV_RATIO,
)


@configclass
class ThunderRecoveryMoeCtsRunnerCfg(RslRlMoeCtsRunnerCfg):
    class_name = "thunder_lab3.training.runner:ThunderMoeCtsRunner"
    num_steps_per_env = 24
    max_iterations = RECOVERY_TARGET_UPDATES
    clip_actions = None
    clip_rewards = 10.0
    save_interval = 500
    log_interval = 1
    experiment_name = RECOVERY_EXPERIMENT_NAME
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    robogauge = RoboGaugeEvaluatorCfg(enabled=False)
    newpose_compat = {
        "cumulative_target": 100000,
        "critic_dim": RECOVERY_CRITIC_DIM,
        "frame_dim": RECOVERY_FRAME_DIM,
        "history_layout": "frame_major_current_last",
    }
    policy = RslRlMoeCtsActorCriticCfg(
        init_noise_std=0.85,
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
        entropy_coef=RECOVERY_ENTROPY_COEF,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        student_encoder_learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        desired_kl=0.01,
        max_grad_norm=1.0,
        teacher_env_ratio=RECOVERY_TEACHER_ENV_RATIO,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=MoeCtsSymmetryCfg(
            # Conditional sagittal mirror (|g_y| > 0.12) active from iter 0: equalizes L/R shortest-path rollover
            # while leaving dead-center supine un-mirrored to prevent Buridan's-ass deadlock!
            use_symmetric_augmentation=True,
            symmetry_class="thunder_lab3.tasks.recovery.mdp.symmetry:ThunderRecoverySymmetry",
        ),
    )


@configclass
class ThunderRecoveryPolishMoeCtsRunnerCfg(ThunderRecoveryMoeCtsRunnerCfg):
    """v0.0.14 3,000-iter breakaway-unstick, tight-creep-brake & narrow-corridor/muddy-wheel polish runner.

    Warmstarts from verified 0 N self-collision v0.0.13-m3000 (Ready=88.3): frees 45-68 Nm static breakaway torque
    against walls/curbs/stairs/rubble (leg_torque_jam 68 Nm @ 0.85 s, leg_pd_tracking_excess 0.52 rad w/ fallen_floor=0.40,
    fallen_reversal uneven_floor=0.25), closes the 0.03-0.08 m/s wet-slope slow-creep deadband, sharpens canonical X-stance
    pose convergence for smoother Loco handovers, tightens narrow corridors to 1.04 m, and adds 8% asymmetric muddy-wheel DR.
    """

    max_iterations = 3000
    save_interval = 500

    def __post_init__(self):
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.student_encoder_learning_rate = 1.2e-4
        self.algorithm.desired_kl = 0.005
        self.algorithm.clip_param = 0.15
        self.algorithm.entropy_coef = 0.0005
        self.algorithm.symmetry_cfg.use_symmetric_augmentation = True
