"""Pure-blind MoE-CTS runner configuration sharing exact Thunder Locomotion v0.0.2 shapes."""
from isaaclab.utils import configclass

from thunder_lab3.tasks.climb.config import (
    CLIMB_ENTROPY_COEF,
    CLIMB_EXPERIMENT_NAME,
    CLIMB_SAVE_INTERVAL,
    CLIMB_STUDENT_LATENT_LOSS_COEF,
    CLIMB_STUDENT_PPO_GRAD,
    CLIMB_TEACHER_ENV_RATIO,
)
from thunder_lab3.tasks.thunder.rsl_rl_cfg import ThunderFreshMoeCtsRunnerCfg


@configclass
class ThunderClimbMoeCtsRunnerCfg(ThunderFreshMoeCtsRunnerCfg):
    """530-D blind Student PPO with 309-D Critic; warmstarts cleanly from Thunder Locomotion v0.0.2 m5000."""

    experiment_name = CLIMB_EXPERIMENT_NAME
    save_interval = CLIMB_SAVE_INTERVAL
    max_iterations = 5000

    def __post_init__(self):
        parent = getattr(super(), "__post_init__", None)
        if callable(parent):
            parent()
        self.algorithm.teacher_env_ratio = CLIMB_TEACHER_ENV_RATIO
        self.algorithm.student_ppo_grad = CLIMB_STUDENT_PPO_GRAD
        self.algorithm.student_latent_loss_coef = CLIMB_STUDENT_LATENT_LOSS_COEF
        self.algorithm.entropy_coef = CLIMB_ENTROPY_COEF


__all__ = ["ThunderClimbMoeCtsRunnerCfg"]
