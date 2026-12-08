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
    """v0.0.13 3,000-iter brake-locked, smooth-leveling all-terrain recovery runner (warmstart from clean v0.0.11 m1001).

    Aligns wheel braking with BrainStem stand_kd=4.5..5.0 & 12.8-17.0 Nm hardware torque, removes slope braking
    reward contradictions, adds slope_slide_brake_penalty + tight 1.20 m in-place terrain promotion, replaces the
    jittery 0-deg L1 cusp with a smooth C-infinity Gaussian leveling cone, removes the thigh-pinching height cap,
    and retains watertight curbs/walled-corridors/L-corners + single-leg thermal derating DR.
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
